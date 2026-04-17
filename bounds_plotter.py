import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import itertools
from matplotlib.path import Path
import warnings
from scipy.spatial import ConvexHull


plt.style.use("ggplot")
plt.style.use("tableau-colorblind10")
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "palatino",

    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,

    
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "savefig.dpi": 300,
  
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.titlecolor": "black",
    "text.color": "black",

    "axes.grid": False,
    "grid.color": "black",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})


@staticmethod
def brauer_12_boundary_fb(d, num=720):
    δ = np.linspace(0, 2*np.pi, num, endpoint=True)
    f = 1.0 - 1.5*np.sin(δ)**2
    b = (np.sqrt(2*(d+2))*np.cos(δ) + np.sqrt(d-1)*np.sin(δ))**2 / (6.0*d)
    return f, b

@staticmethod
def antidegradable_hull_fb(d, num=720):
    f_e, b_e = BoundsPlotter.brauer_12_boundary_fb(d, num=num)
    pts = np.stack([f_e, b_e], axis=1)
    pts = np.vstack([pts, np.array([[ 1.0, 0.0], [-1.0, 0.0]])])
    hull = ConvexHull(pts)
    idx = hull.vertices
    fh = np.append(pts[idx,0], pts[idx[0],0])
    bh = np.append(pts[idx,1], pts[idx[0],1])
    return fh, bh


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

    @staticmethod
    def brauer_12_boundary_fb(d, num=720):
        δ = np.linspace(0, 2*np.pi, num, endpoint=True)
        f = 1.0 - 1.5*np.sin(δ)**2
        b = (np.sqrt(2*(d+2))*np.cos(δ) + np.sqrt(d-1)*np.sin(δ))**2 / (6.0*d)
        return f, b

    @staticmethod
    def antidegradable_hull_fb(d, num=720):
        f_e, b_e = BoundsPlotter.brauer_12_boundary_fb(d, num=num)
        pts = np.stack([f_e, b_e], axis=1)
        pts = np.vstack([pts, np.array([[ 1.0, 0.0], [-1.0, 0.0]])])
        hull = ConvexHull(pts)
        idx = hull.vertices
        fh = np.append(pts[idx,0], pts[idx[0],0])
        bh = np.append(pts[idx,1], pts[idx[0],1])
        return fh, bh

    def _draw_antidegradable_region(self, d):
        """Helper to overlay the antidegradable hull onto the current axes."""
        fh, bh = self.antidegradable_hull_fb(d)
        # Draw a bright, dashed outline with a subtle hatch for visibility over heatmaps
        plt.plot(fh, bh, color='white', linestyle='--', linewidth=1.5)
        plt.fill(fh, bh, facecolor='none', edgecolor='white', hatch='///', alpha=0.4)
        
        # Add a dummy line for the legend
        plt.plot([], [], color='white', linestyle='--', linewidth=1.5, label='Antidegradable Region')
        plt.legend(loc='best', framealpha=0.8)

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
        """Evaluates functions ONLY in the valid region and outside the antidegradable hull."""
        if (self._cached_params is not None and 
            np.array_equal(self._cached_params['f'], f_values) and 
            np.array_equal(self._cached_params['b'], b_values) and 
            self._cached_params['d'] == d):
            return

        print(f"Computing {self.target_name} bound evaluations...")
        self.F, self.B = np.meshgrid(f_values, b_values)
        
        # 1. Initial valid region: b <= 0.5*f + 0.5
        self.valid_mask = self.B <= (0.5 * self.F + 0.5)
        
        # 2. Get the antidegradable hull polygon
        fh, bh = self.antidegradable_hull_fb(d)
        hull_path = Path(np.column_stack([fh, bh]))
        
        # 3. Create a mask for points inside the hull
        # We flatten the grid to use contains_points, then reshape back
        grid_points = np.column_stack((self.F.ravel(), self.B.ravel()))
        inside_hull = hull_path.contains_points(grid_points).reshape(self.F.shape)
        
        # 4. Final valid mask: inside original region AND NOT inside the hull
        self.valid_mask = self.valid_mask & (~inside_hull)
        
        valid_F = self.F[self.valid_mask]
        valid_B = self.B[self.valid_mask]

        # Evaluation logic (same as before)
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
            best_z = np.nanmin(all_z, axis=0) if bound_type == 'upper' else np.nanmax(all_z, axis=0)

        plt.figure(figsize=(10, 8))
        heatmap = plt.pcolormesh(self.F, self.B, best_z, cmap='viridis', shading='auto')
        plt.colorbar(heatmap, label=f'Best {bound_type.capitalize()} Bound Value')
        
        self._draw_antidegradable_region(d)
        self._apply_axes_labels()
        plt.title(f'Best {self._title_prefix}{bound_type.capitalize()} Value ($d = {d}$)')
        plt.tight_layout()
        if filename:
            plt.savefig(filename, bbox_inches='tight')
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
            best_z = np.nanmin(all_z, axis=0) if bound_type == 'upper' else np.nanmax(all_z, axis=0)
        mapped_grid = np.full_like(self.F, np.nan, dtype=float)
        winner_masks = []

        with np.errstate(invalid='ignore'):
            for z_values in all_z:
                if bound_type == 'upper':
                    winner_masks.append(z_values <= (best_z + tolerance))
                else:
                    winner_masks.append(z_values >= (best_z - tolerance))

        winner_masks = np.array(winner_masks, dtype=bool)
        winner_count = winner_masks.sum(axis=0)

        labels = []
        colors = []
        color_values = plt.get_cmap("tab10").colors
        color_index = 0

        for i, func in enumerate(funcs):
            match_mask = self.valid_mask & (winner_count == 1) & winner_masks[i]
            if np.any(match_mask):
                mapped_grid[match_mask] = color_index
                labels.append(func.display_name)
                colors.append(color_values[len(colors) % len(color_values)])
                color_index += 1

        tied_mask = self.valid_mask & (winner_count > 1)
        if np.any(tied_mask):
            mapped_grid[tied_mask] = color_index
            labels.append("Tie")
            colors.append("#b0b0b0")

        if not labels:
            print(f"No finite {bound_type} winners to plot.")
            return

        plt.figure(figsize=(11, 8))
        cmap = mcolors.ListedColormap(colors)

        plt.pcolormesh(
            self.F,
            self.B,
            mapped_grid,
            cmap=cmap,
            shading='auto',
            vmin=-0.5,
            vmax=len(labels) - 0.5,
        )

        handles = [Patch(facecolor=color, edgecolor='none', label=label) for color, label in zip(colors, labels)]
        legend = plt.legend(
            handles=handles,
            title="Winner",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=True,
        )
        legend.get_frame().set_alpha(0.95)

        self._apply_axes_labels()
        plt.title(f'Best {self._title_prefix}{bound_type.capitalize()} Bound ($d = {d}$)')
        plt.tight_layout(rect=(0, 0, 0.82, 1))
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_all_bounds(self, f_values, b_values, d, filename=None):
        self._evaluate_if_needed(f_values, b_values, d)
        
        all_funcs = [('Upper', func, z) for func, z in self.upper_results.items()] + \
                    [('Lower', func, z) for func, z in self.lower_results.items()]
                    
        if not all_funcs:
            print("No bounds registered to plot.")
            return

        for bound_type, func, Z in all_funcs:
            heatmap = plt.pcolormesh(self.F, self.B, Z, cmap='viridis', shading='auto')
            plt.colorbar(heatmap, label=f'{bound_type} Bound Value')
            
            self._apply_axes_labels()
            plt.title(f'{bound_type} Bound [{func.display_name}] ($d = {d}$)')
            plt.tight_layout()
            if filename:
                plt.savefig(filename, bbox_inches='tight')
                print(f"Saved to {filename}")
            plt.show()

    def _plot_diff_helper(self, z1, z2, name1, name2, d, tol=1e-8, filename=None):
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
            plt.savefig(filename, bbox_inches='tight')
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
                best_upper = np.nanmin(list(self.upper_results.values()), axis=0)
                # FIX 1: This should be np.max, not np.min! (Lower bounds want the highest value)
                best_lower = np.nanmax(list(self.lower_results.values()), axis=0)
                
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
                plt.savefig(filename, bbox_inches='tight')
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
