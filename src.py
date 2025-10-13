import numpy as np
from qiskit import transpile
from itertools import product
from qiskit import QuantumCircuit
from qiskit_aer.aerprovider import AerSimulator
from qiskit.visualization import plot_state_city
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

#===============================================================================
#                                 CLASSES
#===============================================================================

class CnotTest:

    def __init__(self, backend, control, targets, preps, shots):
        '''
        A class to run a CNOT test on the specified backend with parameters.
        Args:
            backend (Backend): The backend to run the test on.
            control (int): The qubit to apply the preparation gate on.
            targets (list of int): The qubits to apply the CNOT gate to.
            prep (list of str): The preparation gates to apply before the CNOT gate.
            shots (int): The number of shots for the experiment.
        Other class attributes:
            experiments (list of Experiment): A list to hold the experiments.
        '''

        # Verify the backend.
        deviceName = backend.name
        if '(' in deviceName:
            deviceName = deviceName.split('(')[1].split(')')[0] + '-sim'
        deviceName = deviceName[4:]
        if not (
            deviceName == 'brisbane' or
            deviceName == 'brisbane-sim' or
            deviceName == 'torino' or 
            deviceName == 'torino-sim'
        ):
            raise ValueError(f'Unsupported device: {backend.name}')
        
        self.preps = preps
        self.shots = shots
        self.experiments = []
        self.control = control
        self.targets = targets
        self.backend = backend
        self.deviceName = deviceName
        self.sampler = SamplerV2(mode=self.backend)

    class Experiment:

        def __init__(self, target, prep):
            '''
            A class to hold the data for a single experiment.
            Args:
                target (int): The target qubit for the CNOT gate.
                prep (str): The preparation gate applied before the CNOT gate.
            Other class attributes:
                circuit (QuantumCircuit): The quantum circuit for the experiment.
                tomography (dict): A dictionary to hold the tomography results.
            '''

            self.prep = prep
            self.circuit = None
            self.target = target
            self.tomography = {}
            self.densityMatrix = np.eye(4, dtype=complex) / 4

    def execute(self):
        '''
        Execute the CNOT test.
        '''

        # Generate the Pauli bases for state tomography.
        paulis = genPaulis(2, includeIdentity=False)

        # Create a list to hold the Experiments data objects.
        experiments = []
        
        # Perform the experiment for each target qubit and preparation gate.
        for targetQubit in self.targets:
            for gateName in self.preps:

                # Create new Experiment and QuantumCircuit objects.
                experiment = self.Experiment(targetQubit, gateName)
                circuit = QuantumCircuit(self.backend.num_qubits)

                # Apply the preparation gate to the control qubit.
                if gateName == 'i':
                    pass
                elif gateName == 'h':
                    circuit.h(self.control)
                elif gateName == 'x':
                    circuit.x(self.control)
                elif gateName == 'y':
                    circuit.y(self.control)
                else:
                    raise ValueError(f'Unsupported gate: {gateName}')
                
                # Apply the CNOT gate between the control and target qubits.
                circuit.cx(self.control, targetQubit)

                # Conduct state tomography on the control and target qubits.
                circuitsList = []
                for pauli in paulis:

                    # Add a rotion on the control qubit...
                    currCircuit = circuit.copy()
                    if pauli[0] == 'X':
                        currCircuit.h(self.control)
                    elif pauli[0] == 'Y':
                        currCircuit.sdg(self.control)
                        currCircuit.h(self.control)
                    elif pauli[0] == 'Z':
                        pass
                    else:
                        raise ValueError(f'Unsupported Pauli: {pauli[0]}')

                    # ...and the target qubit.
                    if pauli[1] == 'X':
                        currCircuit.h(targetQubit)
                    elif pauli[1] == 'Y':
                        currCircuit.sdg(targetQubit)
                        currCircuit.h(targetQubit)
                    elif pauli[1] == 'Z':
                        pass
                    else:
                        raise ValueError(f'Unsupported Pauli: {pauli[1]}')

                    # Measure the control and target qubits.
                    currCircuit.measure_active()

                    # Transpile the ideal circuit to an executable circuit.
                    # Note: Optimization level 0 does not reassign qubit numbers.
                    transpiledCircuit = transpile(currCircuit, self.backend, optimization_level=0)

                    # Save the transpiled circuit (only for ZZ to avoid clutter).
                    if pauli == ('Z', 'Z'):
                        experiment.circuit = transpiledCircuit
                        transpiledCircuit.draw(
                            output='mpl',
                            idle_wires=False,
                            filename=f'./circuits/{gateName}({self.control});cx({self.control},{targetQubit});{self.deviceName}.png',    
                        )

                    # Append the transpiled circuit to an execution list.
                    circuitsList.append(transpiledCircuit)
        
                # Run the circuits for one state tomography on the backend.
                jobs = self.sampler.run(circuitsList, shots=self.shots)
                results = jobs.result()

                # Save the results in the Experiment object.
                tomography = {}
                for i, result in enumerate(results):
                    counts = {}
                    bitstrings = result.data.measure.get_bitstrings()
                    for bitstring in bitstrings:
                        counts[bitstring] = counts.get(bitstring, 0) + 1
                    tomography[paulis[i]] = counts
                experiment.tomography = tomography

                # Save the list of Experiments in the class.
                experiments.append(experiment)
        self.experiments = experiments

    def process(self):

        paulis = genPaulis(2, includeIdentity=True)

        for experiment in self.experiments:
            for pauli in paulis:
                eigenvalues = getEigenvalues(pauli)
                key = tuple(value if value != 'I' else 'Z' for value in pauli)

                # Compute the tensor product of Pauli matrices.
                matrix = None
                for i, gate in enumerate(pauli):
                    if i == 0:
                        matrix = np.array(PAULIS[gate])
                    else:
                        matrix = np.kron(matrix, PAULIS[gate])

                # Compute expectation value from measured counts.
                expectation = 0
                counts = experiment.tomography[key]
                for result, count in counts.items():
                    val = result[::-1]
                    expectation += eigenvalues[val] * count / 4 # 2 qubits => 4 states
                expectation /= self.shots

                experiment.densityMatrix += expectation * matrix

    def visualize(self):
        for experiment in self.experiments:
            display(plot_state_city(experiment.densityMatrix, title=f'{experiment.prep}({self.control}); cx({self.control}, {experiment.target}) on {self.deviceName}'))

#===============================================================================
#                                 FUNCTIONS
#===============================================================================

def loadDevices():
    # Load the account with the provided API token.
    with open('./APIs/IBM_API.txt', 'r') as file:
        token = file.read()

    # Connect to the service and retrive the backends.
    service = QiskitRuntimeService(channel='ibm_cloud', token=token)
    brisbane = service.backend('ibm_brisbane')
    torino = service.backend('ibm_torino')
    brisbaneSim = AerSimulator.from_backend(brisbane)
    torinoSim = AerSimulator.from_backend(torino)

    # Verify the backends.
    print(f'Brisbane:           {brisbane}')
    print(f'Torino:             {torino}')
    print(f'Brisbane Simulator: {brisbaneSim}')
    print(f'Torino Simulator:   {torinoSim}')

def genPaulis(numQubits, includeIdentity=True):
    '''
    Generate all possible bases for a given number of qubits.
    PARAMS:
        numQubits (int): The number of qubits in the system.
        includeIdentity (bool): If True, include the identity basis; otherwise, exclude it.
    RETURNS:
        (list): An list of all possible bases for the system, excluding the identity.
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