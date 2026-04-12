import ccap.approx_covariance
import ccap.approx_entanglement_breaking
from ccap.common import run_all_bounds
import ccap.fukuda_gour
import ccap.log2_beta
import ccap.log2_zeta


def main():
    run_all_bounds(
        [
            ccap.log2_beta.register,
            ccap.log2_zeta.register,
            ccap.fukuda_gour.register,
            ccap.approx_entanglement_breaking.register,
            ccap.approx_covariance.register,
        ]
    )


if __name__ == "__main__":
    main()
