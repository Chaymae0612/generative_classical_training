from pathlib import Path

import perceval as pcvl
import numpy as np

from ..helpers.utils import generate_init_state


if __name__ == "__main__":

    # Parameters
    m = 256
    n = 16

    # Output directory
    save_path = Path("datasets")
    save_path.mkdir(parents=True, exist_ok=True)

    # Define unitary, circuit, and input state in Perceval
    U_pcvl = pcvl.Matrix.random_unitary(m)

    circ = pcvl.components.Unitary(U_pcvl)

    init_state = generate_init_state(
        m=m,
        n=n,
        init_state_type="middle_compact",
    )

    init_state_pcvl = pcvl.BasicState(list(init_state))

    # Generate samples with Clifford backend
    backend = pcvl.Clifford2017Backend()
    backend.set_circuit(circ)
    backend.set_input_state(init_state_pcvl)

    clifford_samples = backend.samples(10000)

    # Reformat samples
    samples_clifford_list = []

    for sample in clifford_samples:
        samples_clifford_list.append(list(sample))

    samples_clifford_array = np.array(samples_clifford_list)

    # Check that every sample contains n photons
    assert np.all(
        samples_clifford_array.sum(axis=1) == n
    ), "Some samples do not have the correct photon number."

    # Shuffle
    np.random.shuffle(samples_clifford_array)

    # Split into train and test sets
    X_train = samples_clifford_array[:5000]
    X_test = samples_clifford_array[5000:10000]

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    # Output file paths
    train_file = save_path / f"boson_sampling_U1_train_m{m}_n{n}.csv"
    test_file = save_path / f"boson_sampling_U1_test_m{m}_n{n}.csv"
    unitary_file = save_path / "U1.npy"

    # Save datasets and unitary
    np.savetxt(
        train_file,
        X_train,
        delimiter=",",
        fmt="%d",
    )

    np.savetxt(
        test_file,
        X_test,
        delimiter=",",
        fmt="%d",
    )

    np.save(
        unitary_file,
        np.asarray(U_pcvl),
    )

    print("Saved files:")
    print(train_file)
    print(test_file)
    print(unitary_file)
    