from qcap.common import run_all_bounds
import qcap.max_rains_information
import qcap.rains_information
import qcap.single_letter_ci


def main():
    run_all_bounds(
        [
            qcap.max_rains_information.register,
            qcap.rains_information.register,
            qcap.single_letter_ci.register,
        ]
    )


if __name__ == "__main__":
    main()
