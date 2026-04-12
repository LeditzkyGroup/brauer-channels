import numpy as np

from ccap.common import g, holevo_information_fb, run_single_bound


def register(plotter):
    @plotter.register_upper(name="Approx. Cov.")
    @np.vectorize
    def solve_approx_covariance_bound(f, b, d):
        f_dep = (d * b + 1.0) / (d + 1.0)
        epsilon_cov = abs(f - f_dep) / 2.0
        return holevo_information_fb(f_dep, b, d) + 2.0 * epsilon_cov * np.log2(d) + g(epsilon_cov)


def main():
    run_single_bound(register, "ccap_approx_covariance.png")


if __name__ == "__main__":
    main()
