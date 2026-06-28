import numpy as np
from qiskit import transpile
from itertools import product
from qiskit import QuantumCircuit
from matplotlib import pyplot as plt
from qutip import Qobj, qeye, unstack_columns
from qiskit_aer.aerprovider import AerSimulator
from qiskit.visualization import plot_state_city
from qiskit.quantum_info import random_density_matrix
from qiskit_experiments.library import ProcessTomography
from qiskit_ibm_runtime.fake_provider import FakeAthensV2
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


#===============================================================================
#                                 CONSTANTS
#===============================================================================

PAULIS = {
    'I': np.array([1, 0, 0, 1], dtype=complex).reshape(2,2),
    'X': np.array([0, 1, 1, 0], dtype=complex).reshape(2,2),
    'Y': np.array([0, -1j, 1j, 0], dtype=complex).reshape(2,2),
    'Z': np.array([1, 0, 0, -1], dtype=complex).reshape(2,2)
}

DEVICES = ['kingston', 'fez', 'marrakesh']
SIMULATORS = [f'{device}-sim' for device in DEVICES]
SIMULATORS += ['athens-sim', 'noiseless-sim']
TARGET_UNITARY = np.array([
    [1, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
])

#===============================================================================
#                                 CLASSES
#===============================================================================

class CnotTest:

    def __init__(self, backend, control, targets, shots, directory):
        '''
        A class to run a CNOT test on the specified backend with parameters.
        Args:
            backend (Backend): The backend to run the test on.
            control (int): The qubit to apply the preparation gate on.
            targets (list of int): The qubits to apply the CNOT gate to.
            shots (int): The number of shots for the experiment.
            directory (str): The directory to save the results.
        Other class attributes:
            experiments (list of Experiment): A list to hold the experiments.
        '''

        # Verify the backend.
        if backend.name == 'fake_athens':
            deviceName = 'athens-sim'
        elif 'aer_simulator' in  backend.name:
            deviceName = 'noiseless-sim'
        else:
            deviceName = backend.name
            print(deviceName)
            if '(' in deviceName:
                deviceName = deviceName.split('(')[1].split(')')[0] + '-sim'
            deviceName = deviceName[4:]
            if deviceName not in DEVICES and deviceName not in SIMULATORS:
                raise ValueError(f'Unsupported device: {backend.name}')

        # Save the parameters.
        self.directory = directory
        self.shots = shots
        self.experiments = []
        self.control = control
        self.targets = targets
        self.backend = backend
        self.deviceName = deviceName
        self.sampler = SamplerV2(mode=self.backend)

    class Experiment:

        def __init__(self, target, method):
            '''
            A class to hold the data for a single experiment.
            Args:
                target (int): The target qubit for the CNOT gate.
                method (string): The method of reconstructing the unitary
            Other class attributes:
                circuit (QuantumCircuit): The quantum circuit for the experiment.
                reconstruction (np.array): The reconstruced unitary.
            '''

            self.target = target
            self.method = method
            self.circuit = None
            self.fidelity = None
            self.reconstruction = None

    def execute(
            self,
            processTomography = False,
            procrustesTomography = False,
            linearInversion = False
        ):
        '''
        Execute the CNOT test.
        Args:
            processTomography (bool): If True, run process tomography.
            procrustesTomography (bool): If True, run procrustes tomography.
            linearInversion (bool): If True, run linear inversion.
        '''

        # Create a list to hold the Experiments data objects.
        experiments = []
        
        # Perform the experiment for each target qubit and preparation gates.
        for targetQubit in self.targets:
            print(f'CNOT({self.control}, {targetQubit})')

            # Define a list with the control and target qubits.
            qubitList = [self.control, targetQubit]

            # Run process tomography.
            if processTomography:

                # Create new Experiment and QuantumCircuit objects.
                experiment = self.Experiment(targetQubit, 'process')
                circuit = QuantumCircuit(self.backend.num_qubits)

                # Apply the CNOT gate between the control and target qubits.
                circuit.cx(self.control, targetQubit)
                transpiledCircuit = transpile(circuit, self.backend, optimization_level=0)
                experiment.circuit = transpiledCircuit

                # Execute process tomography on the simulator.
                qptexp = ProcessTomography(
                    transpiledCircuit,
                    # physical_qubits=np.arange(0, self.backend.num_qubits),
                    measurement_indices=qubitList,
                    preparation_indices=qubitList,
                    # basis_indices=(qubitList, qubitList)
                )
                qptdata = qptexp.run(
                    backend=self.backend,
                    shots=self.shots,
                ).block_for_results()

                # Extract the Choi matrix and Krauss operators
                choiMatrix = qptdata.analysis_results('state', dataframe=True).iloc[0].value
                # print(choiMatrix)
                kraussOps = choiToKrauss(choiMatrix)
                kraussList = [(kraussOps[i].dag())*kraussOps[i] for i in range(len(kraussOps))]

                # Verify the Krauss operators.
                diff = np.abs((sum(kraussList) - qeye(4)).full()) # 4 for 2-d state
                if not np.max(diff) < 0.1:  # FIXME: Should be 1e-6
                    print(diff)
                    raise Exception('AR:Sum of the krauss op. not equal to identity')

                # Approximate the unitary from the prominent Krauss operator.
                ew, ev = getSpectrum(choiMatrix.data, 'full')
                maxIdx = findNearestIdx(ew, np.max(ew))
                selectedOp = kraussOps[maxIdx]
                V, D, W = np.linalg.svd(selectedOp.data_as('ndarray'), full_matrices=True)
                reconstructedUnitary = Qobj(V) * Qobj(W)
                reconstructedUnitary = reconstructedUnitary.data_as('ndarray')
                experiment.reconstruction = reconstructedUnitary

                experiment.fidelity = averageFidelity(reconstructedUnitary)

                # Save the list of Experiments in the class.
                experiments.append(experiment)

            if procrustesTomography:
                raise NotImplementedError()

            if linearInversion:
                raise NotImplementedError()

        self.experiments = experiments


    def visualize(self, compact=True):
        '''
        Visualize the density matrices of the experiments.
        Args:
            compact (bool): If True, only display the first and last plots.
        '''

        distance = []
        fidelity = []

        for i, experiment in enumerate(self.experiments):
            # plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}', filename=f'{self.directory}/plots/{experiment.prep[0]}({self.control});{experiment.prep[1]}({experiment.target});cx({self.control},{experiment.target});{self.deviceName}.png')
            # if compact and i not in range(0, len(self.preps)) and i not in range(len(self.experiments)-len(self.preps), len(self.experiments)):
            #     continue
            # display(plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}'))
            distance.append(experiment.target)
            fidelity.append(experiment.fidelity)

        display(plt.plot(distance, fidelity))

    def procrustes(self, in_, out_, numMeas=None, power=None):

        # Prepopulte the measurments as 1's if none is provided - all equal 
        if numMeas == None:
            numMeas = np.ones(in_.shape)
        if power == None:
            power = 1/2

        numIn = in_.size
        numOut = out_.size

        # Linearize the input cell arrays
        in_ = in_.reshape(numIn)
        out_ = out_.reshape(numOut)

        # Compute weighting information 
        standardErrorInv = np.power(numMeas, power)
        w = np.diag(np.sqrt(standardErrorInv))

        # Setup the input and output column vectors
        d2 = in_[1].size
        A = np.zeros((d2,numIn))
        B = np.zeros((d2,numIn))
        for i in range(numIn):
            A[:,i] = np.reshape(in_[i], (d2, 1))
            B[:,i] = np.reshape(out_[i], (d2, 1))

        # Solve for the best fit superoperator
        L = (B @ w) @ np.linalg.pinv(A @ w)

        # Convert superoperator into the Kraus operators
        K = self.kronSelfFactor(L)

        # Convert to compact rank by removingany 
        # Kraus operators that are contributing very litte
        contrib = [np.linalg.norm(x, 'fro') for x in K]
        K = K[abs(contrib) / max(abs(contrib)) > 1e-7]

    def kronSelfFactor(self, K):
        Kave = K.copy()
        K1, K2 = KronProdSVD(K)

        for k in range(K1.size):
            Kave[k] = (K2[k] + np.conj(K1[k])) / 2

        return Kave

#===============================================================================
#                                 FUNCTIONS
#===============================================================================

def loadDevices():
    '''
    Load the IBM Quantum devices and their simulators.
    Returns:
        (dict): A dictionary mapping device names to their backend objects.
    '''
    # Load the account with the provided API token.
    with open('./APIs/IBM_API.txt', 'r') as file:
        token = file.read()

    # Connect to the service and retrive the backends.
    service = QiskitRuntimeService(channel='ibm_cloud', token=token)
    backends = dict()
    for device in DEVICES:
        backends[device] = service.backend(f'ibm_{device}')
        backends[f'{device}-sim'] = AerSimulator.from_backend(backends[device])

    # Get a noiseless simulator and small simulator backends.
    backends['noiseless-sim'] = AerSimulator(method='density_matrix')
    backends['athens-sim'] = FakeAthensV2()

    # Verify the backends.
    for deviceName, backend in backends.items():
        print(f'{deviceName}:'.ljust(15) + f'{backend}')

    return backends

def genPaulis(numQubits, includeIdentity=True):
    '''
    Generate all possible bases for a given number of qubits.
    Args:
        numQubits (int): The number of qubits in the system.
        includeIdentity (bool): If True, include the identity basis.
    Returns:
        (list): A list of all possible bases for the system, excluding identity.
    '''

    if includeIdentity:
        bases = list(p for p in product(['I', 'X', 'Y', 'Z'], repeat=numQubits))
        bases.remove(('I',) * numQubits)
    else:
        bases = list(p for p in product(['X', 'Y', 'Z'], repeat=numQubits))
    return bases

def getEigenvalues(pauliString):
    '''
    Compute eigenvalues of a Pauli string on computational basis states.
    Args:
        pauliString (str): A string of Pauli operators ('I', 'X', 'Y', 'Z').
    Returns:
        dict: Maps each basis state (bitstring) to eigenvalue (+1 or -1).
    '''

    # Generate data structures.
    n = len(pauliString)
    basis = [''.join(p) for p in product(['0', '1'], repeat=n)]
    eigenvalues = dict()

    # Loop over each computational basis state.
    for base in basis:
        eigenvalue = 1

        # Multiply by -1 for each non-I Pauli acting on a |1⟩ qubit.
        for i, val in enumerate(base):
            if pauliString[i] != 'I' and val == '1':
                eigenvalue *= -1

        eigenvalues[base] = eigenvalue

    # Return mapping from basis states to eigenvalues.
    return eigenvalues

def choiToKrauss(choiMatrix):  # 
    '''
    Takes a Choi matrix and returns a list of Kraus operators.
    This is taken 1:1 from qutip:
        https://qutip.org/docs/4.0.2/modules/qutip/superop_reps.html.
    Args:
        choiMatrix (Qobj): The Choi matrix to convert.
    Returns:
        list: A list of Kraus operators as Qobj instances.
    '''

    from scipy import linalg
    vals, vecs = linalg.eig(choiMatrix)
    vecs = [np.array(_) for _ in zip(*vecs)]
    eigenstuff = zip(vals, vecs)
    return [
        Qobj(np.sqrt(val) * unstack_columns(vec)) for val, vec in eigenstuff
    ]

def getSpectrum(rho, modus):
    '''
    Get the spectrum of a matrix in a compact manner.
    Args:
        rho (np.array): The matrix to compute the spectrum of.
        modus (str): 'full' to return all eigenvalues and eigenvectors,
            'red' to return largest eigenvalue and corresponding eigenvector.
    Returns:
        If modus is 'full':
            (tuple): A tuple containing:
                - (np.array): Eigenvalues of the matrix.
                - (list of Qobj): Corresponding eigenvectors as Qobj instances.
        If modus is 'red':
            (tuple): A tuple containing:
                - (float): The largest eigenvalue.
                - (Qobj): The corresponding eigenvector as a Qobj instance.
                - (int): The index of the largest eigenvalue in array.
    '''

    N = rho.shape[0]
    lambda_list, psi_list = np.linalg.eig(rho)
    psi_list_qt = [Qobj(psi_list[:,i]) for i in range(N)]
    if modus=='full':
        return lambda_list, psi_list_qt
    elif modus=='red':     
        lambda_max = np.max(lambda_list) 
        idx_max = findNearestIdx(lambda_list, lambda_max)
        psi_max = psi_list_qt[idx_max]
        return lambda_max, psi_max, idx_max
    else:
        raise Exception('AR: modus has to be either \'full\' or \'red\'')

def findNearestIdx(array, value):
    '''
    Auxillary routine for unitary approximation in the reconstruction routines.
    Args:
        array (np.array): The array to search.
        value (float): The value to find the nearest index for.
    Returns:
        (int): The index of the nearest value in the array.
    '''

    array = np.asarray(array)
    idx = (np.abs(array - value))
    return idx.argmin()

def averageFidelity(reconstructedUnitary, iters=500):
    '''
    Compute the average fidelity between reconstructed and target unitary.
    Args:
        reconstructedUnitary (np.array): Reconstructed unitary matrix.
        iters (int): Number of random input states used for avgerage fidelity.
    Returns:
        (float): The fidelity value.
    '''

    fidelity = 0

    for i in range(iters):
        inputState = random_density_matrix(4).data
        reconstructedOutput = reconstructedUnitary @ inputState @ reconstructedUnitary.conj().T
        trueOutput = TARGET_UNITARY @ inputState @ TARGET_UNITARY.conj().T
        fidelity += np.trace(np.sqrt(
            np.sqrt(trueOutput) @ reconstructedOutput @ np.sqrt(trueOutput)
        )) ** 2

    return fidelity / iters
