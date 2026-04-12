import numpy as np

from ccap.common import fb_to_channel_parameters, run_single_bound


def register(plotter):
    @plotter.register_upper(name="Fukuda-Gour")
    @np.vectorize
    def solve_unital_channel_capacity(f, b, d):
        pprime, qprime = fb_to_channel_parameters(f, b, d)
        return np.log2(1 + (d - 1) * max((pprime + qprime) ** 2, (pprime - qprime) ** 2))


def main():
    run_single_bound(register, "ccap_fukuda_gour.png")


if __name__ == "__main__":
    main()
