import numpy as np

from qcap.common import fb_to_choi_eigs, run_single_bound, zlog2


def register(plotter):
    @plotter.register_lower(name="Single Letter CI")
    @np.vectorize
    def compute_single_letter_ci(f, b, d):
        a, b_ch, c = fb_to_choi_eigs(f, b, d)

        r_plus = d * (d + 1) // 2 - 1
        r_minus = d * (d - 1) // 2

        coherent_info = (zlog2(a) + r_plus * zlog2(b_ch) + r_minus * zlog2(c)) / d
        return max(coherent_info, 0.0)


def main():
    run_single_bound(register, "qcap_single_letter_ci.png")


if __name__ == "__main__":
    main()
