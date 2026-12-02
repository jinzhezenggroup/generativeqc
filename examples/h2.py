from generativeqc import Calculator

# Set device="cuda" to run on a CUDA installation.
calculator = Calculator(method="rhf", basis="sto-3g", device="cpu")
result = calculator.singlepoint(
    [
        ("H", (0.0, 0.0, -0.7)),
        ("H", (0.0, 0.0, 0.7)),
    ],
    properties=("energy", "forces"),
)

print(f"energy = {result.energy:.12f} Eh")
print(f"forces =\n{result.forces}")
print(f"scientific backend = {result.executed_backend}")
