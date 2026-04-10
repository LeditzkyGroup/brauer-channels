import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import itertools
import warnings

class BoundsPlotter:
    def __init__(self, target_name=""):
        """
        Initializes the plotter.
        :param target_name: Optional string describing what is being bounded 
                            (e.g., "Quantum Capacity", "Squashed Entanglement").
        """
        self.target_name = target_name
        self._title_prefix = f"{target_name} " if target_name else ""
        
        self.upper_bounds = []
        self.lower_bounds = []
        
        # Caching states
        self._cached_params = None
        self.F = None
        self.B = None
        self.valid_mask = None
        self.upper_results = {}
        self.lower_results = {}

    def register_upper(self, name=None):
        """Decorator for upper bound functions, accepting an optional LaTeX name."""
        def decorator(func):
            func.display_name = name if name is not None else func.__name__
            self.upper_bounds.append(func)
            self._cached_params = None # Invalidate cache if a new function is added
            return func
        return decorator

    def register_lower(self, name=None):
        """Decorator for lower bound functions, accepting an optional LaTeX name."""
        def decorator(func):
            func.display_name = name if name is not None else func.__name__
            self.lower_bounds.append(func)
            self._cached_params = None # Invalidate cache if a new function is added
            return func
        return decorator

    def _evaluate_if_needed(self, f_values, b_values, d):
        """Evaluates functions ONLY in the valid region and caches the results."""
        if (self._cached_params is not None and 
            np.array_equal(self._cached_params['f'], f_values) and 
            np.array_equal(self._cached_params['b'], b_values) and 
            self._cached_params['d'] == d):
            return

        print(f"Computing {self.target_name} bound evaluations...")
        self.F, self.B = np.meshgrid(f_values, b_values)
        
        # Define the valid region: b <= 0.5*f + 0.5
        self.valid_mask = self.B <= (0.5 * self.F + 0.5)
        
        valid_F = self.F[self.valid_mask]
        valid_B = self.B[self.valid_mask]

        self.upper_results = {}
        for func in self.upper_bounds:
            Z = np.full(self.F.shape, np.nan)
            if len(valid_F) > 0:
                Z[self.valid_mask] = func(valid_F, valid_B, d)
            self.upper_results[func] = Z

        self.lower_results = {}
        for func in self.lower_bounds:
            Z = np.full(self.F.shape, np.nan)
            if len(valid_F) > 0:
                Z[self.valid_mask] = func(valid_F, valid_B, d)
            self.lower_results[func] = Z
            
        self._cached_params = {'f': f_values, 'b': b_values, 'd': d}

    def _apply_axes_labels(self):
        """Helper to consistently apply the trace math labels to the axes."""
        plt.xlabel(r'$f = \mathrm{tr}(\rho F)$', fontsize=12)
        plt.ylabel(r'$b = \mathrm{tr}(\rho B)$', fontsize=12)

    def plot_value_heatmap(self, f_values, b_values, d, bound_type='upper', filename=None):
        self._evaluate_if_needed(f_values, b_values, d)
        
        results_dict = self.upper_results if bound_type == 'upper' else self.lower_results
        if not results_dict:
            print(f"No {bound_type} bounds registered!")
            return

        all_z = list(results_dict.values())
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            best_z = np.min(all_z, axis=0) if bound_type == 'upper' else np.max(all_z, axis=0)

        plt.figure(figsize=(10, 8))
        heatmap = plt.pcolormesh(self.F, self.B, best_z, cmap='viridis', shading='auto')
        plt.colorbar(heatmap, label=f'Best {bound_type.capitalize()} Bound Value')
        
        self._apply_axes_labels()
        plt.title(f'Best {self._title_prefix}{bound_type.capitalize()} Bound Value ($d = {d}$)')
        plt.tight_layout()
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_winner_heatmap(self, f_values, b_values, d, bound_type='upper', tolerance=1e-2, filename=None):
        self._evaluate_if_needed(f_values, b_values, d)
        
        funcs = self.upper_bounds if bound_type == 'upper' else self.lower_bounds
        results_dict = self.upper_results if bound_type == 'upper' else self.lower_results
        
        if not funcs:
            print(f"No {bound_type} bounds registered!")
            return

        all_z = list(results_dict.values())
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            best_z = np.min(all_z, axis=0) if bound_type == 'upper' else np.max(all_z, axis=0)
            
        state_grid = np.zeros_like(self.F, dtype=int)
        func_names = [func.display_name for func in funcs]

        with np.errstate(invalid='ignore'):
            for i, z_values in enumerate(all_z):
                if bound_type == 'upper':
                    is_winner_or_tied = z_values <= (best_z + tolerance)
                else:
                    is_winner_or_tied = z_values >= (best_z - tolerance)
                    
                state_grid += is_winner_or_tied * (1 << i) 

        unique_states = np.unique(state_grid[self.valid_mask])
        mapped_grid = np.full_like(self.F, np.nan, dtype=float)
        labels = []

        for color_index, state in enumerate(unique_states):
            if state == 0: continue 
            match_mask = (state_grid == state) & self.valid_mask
            mapped_grid[match_mask] = color_index
            tied_funcs = [func_names[i] for i in range(len(funcs)) if (state & (1 << i))]
            labels.append(" = ".join(tied_funcs))

        plt.figure(figsize=(11, 8))
        num_unique_states = len(labels)
        cmap = plt.get_cmap('Set3', num_unique_states)

        heatmap = plt.pcolormesh(self.F, self.B, mapped_grid, cmap=cmap, shading='auto', 
                                 vmin=-0.5, vmax=num_unique_states - 0.5)

        cbar = plt.colorbar(heatmap, ticks=np.arange(num_unique_states))
        cbar.ax.set_yticklabels(labels)
        cbar.set_label(f'Winning {bound_type.capitalize()} Bound(s)')

        self._apply_axes_labels()
        plt.title(f'Tightest {self._title_prefix}{bound_type.capitalize()} Bounds ($d = {d}$)')
        plt.tight_layout()
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_all_bounds(self, f_values, b_values, d, filename=None):
        self._evaluate_if_needed(f_values, b_values, d)
        
        all_funcs = [('Upper', func, z) for func, z in self.upper_results.items()] + \
                    [('Lower', func, z) for func, z in self.lower_results.items()]
                    
        if not all_funcs:
            print("No bounds registered for sanity checks.")
            return

        for bound_type, func, Z in all_funcs:
            plt.figure(figsize=(8, 6))
            heatmap = plt.pcolormesh(self.F, self.B, Z, cmap='viridis', shading='auto')
            plt.colorbar(heatmap, label=f'{bound_type} Bound Value')
            
            self._apply_axes_labels()
            plt.title(f'Sanity Check: {bound_type} Bound [{func.display_name}] ($d = {d}$)')
            plt.tight_layout()
            if filename:
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                print(f"Saved to {filename}")
            plt.show()

    def _plot_diff_helper(self, z1, z2, name1, name2, d, tol=1e-6, filename=None):
        difference = z1 - z2

        # Treat tiny differences as zero
        difference = np.where(np.abs(difference) < tol, 0.0, difference)

        # Mask invalid entries
        D = np.ma.masked_invalid(difference)
        finite = D.compressed()
        if finite.size == 0:
            print(f"No finite values to plot for {name1} vs {name2}.")
            return

        plt.figure(figsize=(10, 8))

        dmin = finite.min()
        dmax = finite.max()

        if dmin >= 0:
            heatmap = plt.pcolormesh(
                self.F, self.B, D,
                cmap="viridis",
                shading="auto",
                vmin=0.0,
                vmax=dmax
            )
        else:
            m = np.max(np.abs(finite))
            norm = mcolors.TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m)
            heatmap = plt.pcolormesh(
                self.F, self.B, D,
                cmap="RdBu",
                shading="auto",
                norm=norm
            )

        plt.colorbar(heatmap, label=f"Difference ({name1} - {name2})")
        self._apply_axes_labels()
        plt.title(f"Difference: {name1} vs {name2} ($d = {d}$)")
        plt.tight_layout()
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_pairwise_differences(self, f_values, b_values, d, bound_type='upper'):
        self._evaluate_if_needed(f_values, b_values, d)
        
        funcs = self.upper_bounds if bound_type == 'upper' else self.lower_bounds
        results_dict = self.upper_results if bound_type == 'upper' else self.lower_results
        
        if len(funcs) < 2:
            print(f"Not enough {bound_type} bounds registered to perform pairwise comparisons.")
            return
            
        pairs = list(itertools.combinations(funcs, 2))
        
        for func1, func2 in pairs:
            z1 = results_dict[func1]
            z2 = results_dict[func2]
            self._plot_diff_helper(z1, z2, func1.display_name, func2.display_name, d)

    def plot_difference_heatmap(self, f_values, b_values, d, filename=None):
            self._evaluate_if_needed(f_values, b_values, d)
            
            if not self.upper_results or not self.lower_results:
                print("Both upper and lower bounds are required for the difference plot.")
                return

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                # Keep these as np.min and np.max to propagate NaNs at specific points
                best_upper = np.min(list(self.upper_results.values()), axis=0)
                # FIX 1: This should be np.max, not np.min! (Lower bounds want the highest value)
                best_lower = np.max(list(self.lower_results.values()), axis=0)
                
            difference = best_upper - best_lower

            plt.figure(figsize=(10, 8))
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                # FIX 2: Use nanmin/nanmax here to calculate color bounds
                diff_min, diff_max = np.nanmin(difference), np.nanmax(difference)
            
            if diff_min >= 0:
                heatmap = plt.pcolormesh(self.F, self.B, difference, cmap='viridis', shading='auto')
            else:
                vmin = diff_min if diff_min < 0 else -1e-5
                vmax = diff_max if diff_max > 0 else 1e-5
                norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0., vmax=vmax)
                heatmap = plt.pcolormesh(self.F, self.B, difference, cmap='RdBu', shading='auto', norm=norm)

            plt.colorbar(heatmap, label=r'Difference (Upper $-$ Lower)')
            self._apply_axes_labels()
            
            if diff_min >= 0:
                plt.title(f'{self._title_prefix}Gap Between Bounds ($d = {d}$)\n(All bounds strictly feasible)')
            else:
                plt.title(f'{self._title_prefix}Gap Between Bounds ($d = {d}$)\nPositive = Feasible, Negative = Infeasible')
                
            plt.tight_layout()
            if filename:
                plt.savefig(filename, dpi=300, bbox_inches='tight')
                print(f"Saved to {filename}")
            plt.show()
            
    def get_bound_values(self, name, f_values, b_values, d):
        self._evaluate_if_needed(f_values, b_values, d)

        all_results = {**self.upper_results, **self.lower_results}
        
        for func, values in all_results.items():
            if func.display_name == name or func.__name__ == name:
                return values
        
        available_names = [f.display_name for f in all_results.keys()]
        raise ValueError(f"Bound '{name}' not found. Available: {available_names}")