import os
import json
import numpy as np
from scipy import linalg
from itertools import product
from qiskit import QuantumCircuit
from qiskit import transpile, qasm3
from qutip import Qobj, unstack_columns
from qiskit_aer.aerprovider import AerSimulator
from qiskit.visualization import plot_state_city
from qiskit_experiments.library import ProcessTomography
from qiskit_ibm_runtime.fake_provider import FakeAthensV2
from qiskit.quantum_info import DensityMatrix, partial_trace
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from openquantum_sdk.clients import SchedulerClient, JobSubmissionConfig
from openquantum_sdk.auth import ClientCredentials, ClientCredentialsAuth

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
SIMULATORS= [f'{device}-sim' for device in DEVICES]

#===============================================================================
#                                 CLASSES
#===============================================================================

class CnotTest:

    def __init__(self, backend, control, targets, preps, shots, directory):
        '''
        A class to run a CNOT test on the specified backend with parameters.
        Args:
            backend (Backend): The backend to run the test on.
            control (int): The qubit to apply the preparation gate on.
            targets (list of int): The qubits to apply the CNOT gate to.
            prep (list of list): The preparation gates to apply before the CNOT gate.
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
            if '(' in deviceName:
                deviceName = deviceName.split('(')[1].split(')')[0] + '-sim'
            deviceName = deviceName[4:]
            if deviceName not in DEVICES and deviceName not in SIMULATORS:
                raise ValueError(f'Unsupported device: {backend.name}')

        # Save the parameters.
        self.directory = directory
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
                prep (list): The preparation gates applied before the CNOT gate.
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

        print('Begin experiments')

        # Generate the Pauli bases for state tomography.
        pauliList = genPaulis(2, includeIdentity=False)

        # Create a list to hold the Experiments data objects.
        experiments = []
        
        # Perform the experiment for each target qubit and preparation gates.
        for targetQubit in self.targets:

            print(f'CNOT({self.control}, {targetQubit})')

            for prep in self.preps:

                # Create new Experiment and QuantumCircuit objects.
                experiment = self.Experiment(targetQubit, prep)
                circuit = QuantumCircuit(self.backend.num_qubits)

                # Define a list with the control and target qubits.
                qubitList = [self.control, targetQubit]

                # Apply the preparation gates to the control and target qubits.
                for i, gateName in enumerate(prep):
                    if gateName == 'i':
                        pass
                    elif gateName == 'h':
                        circuit.h(qubitList[i])
                    elif gateName == 'x':
                        circuit.x(qubitList[i])
                    elif gateName == 'y':
                        circuit.y(qubitList[i])
                    else:
                        raise ValueError(f'Unsupported gate: {gateName}')
                
                # Apply the CNOT gate between the control and target qubits.
                circuit.cx(self.control, targetQubit)

                # Conduct state tomography on the control and target qubits.
                circuitsList = []
                for paulis in pauliList:
                    currCircuit = circuit.copy()

                    # Add a rotion on the control and target qubits.
                    for i, pauli in enumerate(paulis):
                        if pauli == 'X':
                            currCircuit.h(qubitList[i])
                        elif pauli == 'Y':
                            currCircuit.sdg(qubitList[i])
                            currCircuit.h(qubitList[i])
                        elif pauli == 'Z':
                            pass
                        else:
                            raise ValueError(f'Unsupported Pauli: {pauli}')

                    # Measure the control and target qubits.
                    currCircuit.measure_active()

                    # Transpile the ideal circuit to an executable circuit.
                    # Note: Optimization level 0 does not reassign qubit numbers.
                    transpiledCircuit = transpile(currCircuit, self.backend, optimization_level=0)

                    # Save the transpiled circuit (only for ZZ to avoid clutter).
                    if paulis == ('Z', 'Z'):
                        experiment.circuit = transpiledCircuit
                        transpiledCircuit.draw(
                            output='mpl',
                            idle_wires=False,
                            filename=f'{self.directory}/circuits/{prep[0]}({self.control});{prep[1]}({targetQubit});cx({self.control},{targetQubit});{self.deviceName}.png',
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
                    bitstrings = result.data.meas.get_bitstrings()
                    for bitstring in bitstrings:
                        counts[bitstring] = counts.get(bitstring, 0) + 1
                    tomography[pauliList[i]] = counts
                experiment.tomography = tomography
                with open(f'{self.directory}/results/{prep[0]}({self.control});{prep[1]}({targetQubit});cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
                    file.write(str(experiment.tomography))

                # Save the list of Experiments in the class.
                experiments.append(experiment)
        self.experiments = experiments

        print('End experiments')

    def process(self):
        '''
        Process the tomography data to compute density matrices.
        '''

        print('Begin processing')

        # Generate all Pauli bases for 2 qubits (including identity).
        paulis = genPaulis(2, includeIdentity=True)

        # Compute the density matrix for each experiment.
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

                # Save the density matrix to a file.
                np.save(f'{self.directory}/matrices/{experiment.prep[0]}({self.control});{experiment.prep[1]}({experiment.target});cx({self.control},{experiment.target});{self.deviceName}.npy', experiment.densityMatrix)

        print('End processing')

    def visualize(self, compact=True):
        '''
        Visualize the density matrices of the experiments.
        Args:
            compact (bool): If True, only display the first and last plots.
        '''

        print('Begin visualization')

        for i, experiment in enumerate(self.experiments):
            plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}', filename=f'{self.directory}/plots/{experiment.prep[0]}({self.control});{experiment.prep[1]}({experiment.target});cx({self.control},{experiment.target});{self.deviceName}.png')
            if compact and i not in range(0, len(self.preps)) and i not in range(len(self.experiments)-len(self.preps), len(self.experiments)):
                continue
            display(plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}'))

        print('End visualization')

    def processTomography(self):
        '''
        Perform process tomography on distant CNOT gates.
        '''

        # Loop over each target qubit to perform process tomography.
        for targetQubit in self.targets:

            # Define a list with the control and target qubits.
            preparationList = [self.control, targetQubit]
            measurementList= [targetQubit - 1, targetQubit]

            # Create new Experiment and QuantumCircuit objects.
            experiment = self.Experiment(targetQubit, 'process')
            circuit = QuantumCircuit(self.backend.num_qubits)

            # Apply the CNOT gate between the control and target qubits.
            for i in range(self.control, targetQubit - 1):
                circuit.swap(i, i + 1)
            circuit.cx(targetQubit - 1, targetQubit)
            transpiledCircuit = transpile(circuit, self.backend, optimization_level=0)
            display(transpiledCircuit.draw(output='mpl'))
            experiment.circuit = transpiledCircuit

            # Execute process tomography on the simulator.
            qptexp = ProcessTomography(
                transpiledCircuit,
                measurement_indices=measurementList,
                preparation_indices=preparationList,
            )
            qptdata = qptexp.run(
                backend=self.backend,
                shots=self.shots,
            ).block_for_results()

            # Extract the Choi matrix and Kraus operators
            choiMatrix = qptdata.analysis_results('state', dataframe=True).iloc[0].value
            print(qptdata.analysis_results('state', dataframe=True).iloc[0].value)
            krausOps = choiToKraus(choiMatrix)
            krausList = [(krausOps[i].dag())*krausOps[i] for i in range(len(krausOps))]
            with open(f'{self.directory}/processTomography/choi/cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
                file.write(str(choiMatrix))
            with open(f'{self.directory}/processTomography/kraus/cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
                file.write(str(krausList))

class CnotTestOpenQuantum:

    def __init__(self, backendName, backendQubits, control, targets, preps, shots, directory):
        '''
        A class to run a CNOT test on the specified backend with parameters.
        Args:
            backendName (str): The name of the backend to run the test on.
            backendQubits (int): The number of qubits in the backend.
            control (int): The qubit to apply the preparation gate on.
            targets (list of int): The qubits to apply the CNOT gate to.
            prep (list of list): The preparation gates to apply before the CNOT gate.
            shots (int): The number of shots for the experiment.
            directory (str): The directory to save the results.
        Other class attributes:
            experiments (list of Experiment): A list to hold the experiments.
        '''

        # Save the parameters.
        self.directory = directory
        self.preps = preps
        self.shots = shots
        self.experiments = []
        self.control = control
        self.targets = targets
        self.backendName = backendName
        self.backendQubits = backendQubits

    class Experiment:

        def __init__(self, target, prep):
            '''
            A class to hold the data for a single experiment.
            Args:
                target (int): The target qubit for the CNOT gate.
                prep (list): The preparation gates applied before the CNOT gate.
            Other class attributes:
                circuit (QuantumCircuit): The quantum circuit for the experiment.
                tomography (dict): A dictionary to hold the tomography results.
            '''

            self.prep = prep
            self.circuit = None
            self.target = target
            self.tomography = {}
            self.densityMatrix = np.eye(4, dtype=complex) / 4

    def prepareQasm(self):
        '''
        Prepare the QASM string for the CNOT test.
        '''

        for file in os.listdir(f'{self.directory}/qasm'):
            os.remove(f'{self.directory}/qasm/{file}')

        # Generate the Pauli bases for state tomography.
        pauliList = genPaulis(2, includeIdentity=False)
        
        # Perform the experiment for each target qubit and preparation gates.
        for targetQubit in self.targets:

            print(f'CNOT({self.control}, {targetQubit})')

            for prep in self.preps:

                # Create new Experiment and QuantumCircuit objects.
                experiment = self.Experiment(targetQubit, prep)
                circuit = QuantumCircuit(self.backendQubits)

                # Define a list with the control and target qubits.
                qubitList = [self.control, targetQubit]

                # Apply the preparation gates to the control and target qubits.
                for i, gateName in enumerate(prep):
                    if gateName == 'i':
                        pass
                    elif gateName == 'h':
                        circuit.h(qubitList[i])
                    elif gateName == 'x':
                        circuit.x(qubitList[i])
                    elif gateName == 'y':
                        circuit.y(qubitList[i])
                    else:
                        raise ValueError(f'Unsupported gate: {gateName}')
                
                # Apply the CNOT gate between the control and target qubits.
                for qubit in range(self.control, targetQubit):
                    circuit.cx(qubit, qubit+1)

                # Conduct state tomography on the control and target qubits.
                for paulis in pauliList:
                    currCircuit = circuit.copy()

                    # Add a rotion on the control and target qubits.
                    for i, pauli in enumerate(paulis):
                        if pauli == 'X':
                            currCircuit.h(qubitList[i])
                        elif pauli == 'Y':
                            currCircuit.sdg(qubitList[i])
                            currCircuit.h(qubitList[i])
                        elif pauli == 'Z':
                            pass
                        else:
                            raise ValueError(f'Unsupported Pauli: {pauli}')

                    # Measure the control and target qubits.
                    currCircuit.measure_active()

                    # Savethe circuit to a qasm file.
                    qasm = qasm3.dumps(currCircuit)
                    with open(
                        f'{self.directory}/qasm/{prep[0]}({self.control});{prep[1]}({targetQubit});cx({self.control},{targetQubit}).qasm',
                        'w+'
                    ) as file:
                        file.write(qasm)

                    # Save the circuit (only for ZZ to avoid clutter).
                    if paulis == ('Z', 'Z'):
                        experiment.circuit = currCircuit
                        currCircuit.draw(
                            output='mpl',
                            idle_wires=False,
                            filename=f'{self.directory}/circuits/{prep[0]}({self.control});{prep[1]}({targetQubit});cx({self.control},{targetQubit}).png',
                        )

    def executeQasm(self):

        # Load the account with the provided API token.
        with open('./APIs/OpenQuantum_ID.txt', 'r') as file:
            id = file.read()
        with open('./APIs/OpenQuantum_API.txt', 'r') as file:
            secret = file.read()

        auth = ClientCredentialsAuth(
            creds=ClientCredentials(
                client_id=id,
                client_secret=secret,
            ),
        )

        scheduler = SchedulerClient(auth=auth)

        for filename in os.listdir(f'{self.directory}/qasm'):
            jobname = filename[:-5]

            config = JobSubmissionConfig(
                backend_class_id=self.backendName,
                name=jobname,
                job_subcategory_id='oth:oth',  # Physics
                shots=self.shots,
            )

            job = scheduler.submit_job(config, file_path=f'{self.directory}/qasm/{filename}')

            print(f'Job Name: {jobname}')
            print(f'Job ID:   {job.id}')

            output = scheduler.download_job_output(job)
            print(f'Results:  {output}')

            with open(f'{self.directory}/output/{jobname}.txt', 'w+') as file:
                file.write(json.dumps(output))

        scheduler.close()

    #                 # Append the transpiled circuit to an execution list.
    #                 circuitsList.append(transpiledCircuit)
        
    #             # Run the circuits for one state tomography on the backend.
    #             jobs = self.sampler.run(circuitsList, shots=self.shots)
    #             results = jobs.result()

    #             # Save the results in the Experiment object.
    #             tomography = {}
    #             for i, result in enumerate(results):
    #                 counts = {}
    #                 bitstrings = result.data.meas.get_bitstrings()
    #                 for bitstring in bitstrings:
    #                     counts[bitstring] = counts.get(bitstring, 0) + 1
    #                 tomography[pauliList[i]] = counts
    #             experiment.tomography = tomography
    #             with open(f'{self.directory}/results/{prep[0]}({self.control});{prep[1]}({targetQubit});cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
    #                 file.write(str(experiment.tomography))

    #             # Save the list of Experiments in the class.
    #             experiments.append(experiment)
    #     self.experiments = experiments

    def process(self):
        '''
        Process the tomography data to compute density matrices.
        '''

        print('Begin processing')

        # Generate all Pauli bases for 2 qubits (including identity).
        paulis = genPaulis(2, includeIdentity=True)

        # Compute the density matrix for each experiment.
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

                # Save the density matrix to a file.
                np.save(f'{self.directory}/matrices/{experiment.prep[0]}({self.control});{experiment.prep[1]}({experiment.target});cx({self.control},{experiment.target});{self.deviceName}.npy', experiment.densityMatrix)

        print('End processing')

    def visualize(self, compact=True):
        '''
        Visualize the density matrices of the experiments.
        Args:
            compact (bool): If True, only display the first and last plots.
        '''

        print('Begin visualization')

        for i, experiment in enumerate(self.experiments):
            plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}', filename=f'{self.directory}/plots/{experiment.prep[0]}({self.control});{experiment.prep[1]}({experiment.target});cx({self.control},{experiment.target});{self.deviceName}.png')
            if compact and i not in range(0, len(self.preps)) and i not in range(len(self.experiments)-len(self.preps), len(self.experiments)):
                continue
            display(plot_state_city(experiment.densityMatrix, title=f'{experiment.prep[0]}({self.control}); {experiment.prep[1]}({experiment.target}); cx({self.control}, {experiment.target}) on {self.deviceName}'))

        print('End visualization')

    def processTomography(self):
        '''
        Perform process tomography on distant CNOT gates.
        '''

        # Loop over each target qubit to perform process tomography.
        for targetQubit in self.targets:

            # Define a list with the control and target qubits.
            preparationList = [self.control, targetQubit]
            measurementList= [targetQubit - 1, targetQubit]

            # Create new Experiment and QuantumCircuit objects.
            experiment = self.Experiment(targetQubit, 'process')
            circuit = QuantumCircuit(self.backend.num_qubits)

            # Apply the CNOT gate between the control and target qubits.
            for i in range(self.control, targetQubit - 1):
                circuit.swap(i, i + 1)
            circuit.cx(targetQubit - 1, targetQubit)
            transpiledCircuit = transpile(circuit, self.backend, optimization_level=0)
            display(transpiledCircuit.draw(output='mpl'))
            experiment.circuit = transpiledCircuit

            # Execute process tomography on the simulator.
            qptexp = ProcessTomography(
                transpiledCircuit,
                measurement_indices=measurementList,
                preparation_indices=preparationList,
            )
            qptdata = qptexp.run(
                backend=self.backend,
                shots=self.shots,
            ).block_for_results()

            # Extract the Choi matrix and Kraus operators
            choiMatrix = qptdata.analysis_results('state', dataframe=True).iloc[0].value
            print(qptdata.analysis_results('state', dataframe=True).iloc[0].value)
            krausOps = choiToKraus(choiMatrix)
            krausList = [(krausOps[i].dag())*krausOps[i] for i in range(len(krausOps))]
            with open(f'{self.directory}/processTomography/choi/cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
                file.write(str(choiMatrix))
            with open(f'{self.directory}/processTomography/kraus/cx({self.control},{targetQubit});{self.deviceName}.txt', 'w+') as file:
                file.write(str(krausList))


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
        includeIdentity (bool): If True, include the identity basis; otherwise, exclude it.
    Returns:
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

def choiToKraus(choiMatrix):
    '''
    Takes a Choi matrix and returns a list of Kraus operators.
    This is taken 1:1 from qutip:
        https://qutip.org/docs/4.0.2/modules/qutip/superop_reps.html.
    Args:
        choiMatrix (Qobj): The Choi matrix to convert.
    Returns:
        list: A list of Kraus operators as Qobj instances.
    '''

    vals, vecs = linalg.eig(choiMatrix)
    vecs = [np.array(_) for _ in zip(*vecs)]
    eigenstuff = zip(vals, vecs)
    return [
        Qobj(np.sqrt(val) * unstack_columns(vec)) for val, vec in eigenstuff
    ]
