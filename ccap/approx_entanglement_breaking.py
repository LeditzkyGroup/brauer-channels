import numpy as np

from ccap.common import g, holevo_information_fb, run_single_bound


def register(plotter):
    @plotter.register_upper(name="Approx. EB")
    @np.vectorize
    def solve_approx_entanglement_breaking_bound(f, b, d):
        f_eb = max(f, 0.0)
        b_eb = min(b, 1.0 / d)
        epsilon_eb = max(-f, 0.0) / 2.0 + max(b - 1.0 / d, 0.0)
        return holevo_information_fb(f_eb, b_eb, d) + 2.0 * epsilon_eb * np.log2(d) + g(epsilon_eb)


def main():
    run_single_bound(register, "ccap_approx_entanglement_breaking.png")


if __name__ == "__main__":
    main()
