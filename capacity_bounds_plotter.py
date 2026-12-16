import itertools
import os
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path


plot_figure_size = (7.8, 5.4)
plot_style = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 16,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "figure.figsize": plot_figure_size,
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
}


def apply_bounds_plot_style() -> None:
    plt.style.use("ggplot")
    plt.style.use("tableau-colorblind10")
    plt.rcParams.update(plot_style)


def polygon_region_mask(f_grid, b_grid, polygon):
    polygon = np.asarray(polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError("polygon must be an array of (f, b) vertices")

    points = np.column_stack([f_grid.ravel(), b_grid.ravel()])
    return Path(polygon).contains_points(points, radius=1e-12).reshape(f_grid.shape)


apply_bounds_plot_style()


class BoundsPlotter:
    def __init__(self, target_name="", excluded_region_mask=None):
        self.target_name = target_name
        self._title_prefix = f"{target_name} " if target_name else ""
        self.excluded_region_mask = excluded_region_mask
        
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
            self._cached_params = None
            return func
        return decorator

    def register_lower(self, name=None):
        """Decorator for lower bound functions, accepting an optional LaTeX name."""
        def decorator(func):
            func.display_name = name if name is not None else func.__name__
            self.lower_bounds.append(func)
            self._cached_params = None
            return func
        return decorator

    def _excluded_mask(self, d):
        if self.excluded_region_mask is None:
            return np.zeros(self.F.shape, dtype=bool)

        mask = np.asarray(self.excluded_region_mask(self.F, self.B, d), dtype=bool)
        if mask.shape != self.F.shape:
            raise ValueError("excluded_region_mask must return an array matching the plot grid")
        return mask

    def _evaluate_function_in_chunks(
        self,
        func,
        valid_f,
        valid_b,
        d,
        chunk_size=None,
        progress_callback=None,
        bound_type="upper",
        func_index=0,
        func_total=1,
    ):
        total_points = len(valid_f)
        values = np.full(total_points, np.nan)
        if total_points == 0:
            return values

        if chunk_size is None or chunk_size <= 0 or chunk_size >= total_points:
            values[:] = func(valid_f, valid_b, d)
            if progress_callback is not None:
                progress_callback(
                    bound_type=bound_type,
                    func_name=func.display_name,
                    func_index=func_index,
                    func_total=func_total,
                    points_done=total_points,
                    points_total=total_points,
                )
            return values

        for start in range(0, total_points, chunk_size):
            stop = min(start + chunk_size, total_points)
            values[start:stop] = func(valid_f[start:stop], valid_b[start:stop], d)
            if progress_callback is not None:
                progress_callback(
                    bound_type=bound_type,
                    func_name=func.display_name,
                    func_index=func_index,
                    func_total=func_total,
                    points_done=stop,
                    points_total=total_points,
                )
        return values

    def _evaluate_if_needed(
        self,
        f_values,
        b_values,
        d,
        chunk_size=None,
        progress_callback=None,
    ):
        """Evaluates functions ONLY in the valid region and caches the results."""
        if (self._cached_params is not None and 
            np.array_equal(self._cached_params['f'], f_values) and 
            np.array_equal(self._cached_params['b'], b_values) and 
            self._cached_params['d'] == d and
            self._cached_params['excluded_region_mask'] == id(self.excluded_region_mask)):
            return

        print(f"Computing {self.target_name} bound evaluations...")
        self.F, self.B = np.meshgrid(f_values, b_values)
        
        self.valid_mask = (
            (self.F >= -1.0)
            & (self.F <= 1.0)
            & (self.B >= 0.0)
            & (self.B <= (0.5 * self.F + 0.5))
        )
        self.valid_mask &= ~self._excluded_mask(d)
        
        valid_F = self.F[self.valid_mask]
        valid_B = self.B[self.valid_mask]

        upper_total = len(self.upper_bounds)
        lower_total = len(self.lower_bounds)
        self.upper_results = {}
        for func_index, func in enumerate(self.upper_bounds):
            Z = np.full(self.F.shape, np.nan)
            if len(valid_F) > 0:
                Z[self.valid_mask] = self._evaluate_function_in_chunks(
                    func,
                    valid_F,
                    valid_B,
                    d,
                    chunk_size=chunk_size,
                    progress_callback=progress_callback,
                    bound_type="upper",
                    func_index=func_index,
                    func_total=upper_total,
                )
            self.upper_results[func] = Z

        self.lower_results = {}
        for func_index, func in enumerate(self.lower_bounds):
            Z = np.full(self.F.shape, np.nan)
            if len(valid_F) > 0:
                Z[self.valid_mask] = self._evaluate_function_in_chunks(
                    func,
                    valid_F,
                    valid_B,
                    d,
                    chunk_size=chunk_size,
                    progress_callback=progress_callback,
                    bound_type="lower",
                    func_index=func_index,
                    func_total=lower_total,
                )
            self.lower_results[func] = Z
            
        self._cached_params = {
            'f': f_values,
            'b': b_values,
            'd': d,
            'excluded_region_mask': id(self.excluded_region_mask),
        }

    def _apply_axes_labels(self):
        """Helper to consistently apply the trace math labels to the axes."""
        plt.xlabel(r'$f = \mathrm{tr}(\rho F)$')
        plt.ylabel(r'$b = \mathrm{tr}(\rho B)$')

    def _draw_overlay_polygon(
        self,
        overlay_polygon,
        facecolor="white",
        alpha=1.0,
        edgecolor="black",
        label=None,
    ):
        if overlay_polygon is None:
            return []

        polygon = np.asarray(overlay_polygon, dtype=float)
        closed_polygon = np.vstack([polygon, polygon[0]])
        plt.fill(
            polygon[:, 0],
            polygon[:, 1],
            facecolor=facecolor,
            alpha=alpha,
            edgecolor='none',
            zorder=3,
        )
        plt.plot(
            closed_polygon[:, 0],
            closed_polygon[:, 1],
            color=edgecolor,
            linewidth=2.0,
            zorder=4,
        )
        if label is None:
            return []
        return [Line2D([0], [0], color=edgecolor, linewidth=2.0, label=label)]

    def plot_value_heatmap(
        self,
        f_values,
        b_values,
        d,
        bound_type='upper',
        filename=None,
        overlay_polygon=None,
        overlay_facecolor="white",
        overlay_alpha=1.0,
        overlay_edgecolor="black",
        overlay_label=None,
        chunk_size=None,
        progress_callback=None,
    ):
        self._evaluate_if_needed(
            f_values,
            b_values,
            d,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        
        results_dict = self.upper_results if bound_type == 'upper' else self.lower_results
        if not results_dict:
            print(f"No {bound_type} bounds registered!")
            return

        all_z = list(results_dict.values())
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            best_z = np.nanmin(all_z, axis=0) if bound_type == 'upper' else np.nanmax(all_z, axis=0)

        plt.figure(figsize=plot_figure_size)
        heatmap = plt.pcolormesh(self.F, self.B, best_z, cmap='viridis', shading='auto')
        plt.colorbar(heatmap, label=f'Best {bound_type.capitalize()} Bound Value')

        handles = self._draw_overlay_polygon(
            overlay_polygon,
            facecolor=overlay_facecolor,
            alpha=overlay_alpha,
            edgecolor=overlay_edgecolor,
            label=overlay_label,
        )
        if handles:
            legend = plt.legend(handles=handles, loc="best", frameon=True)
            legend.get_frame().set_alpha(0.95)
        
        self._apply_axes_labels()
        plt.title(f'Best {self._title_prefix}{bound_type.capitalize()} Value ($d = {d}$)')
        plt.tight_layout()
        if filename:
            plt.savefig(filename, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_winner_heatmap(
        self,
        f_values,
        b_values,
        d,
        bound_type='upper',
        tolerance=1e-2,
        filename=None,
        overlay_polygon=None,
        overlay_facecolor="black",
        overlay_alpha=1.0,
        overlay_edgecolor="black",
        overlay_label=None,
        legend_label_map=None,
        legend_color_map=None,
        legend_title="Winner",
        legend_loc="center left",
        legend_bbox_to_anchor=(1.02, 0.5),
        legend_framealpha=0.95,
        show_tie_in_legend=True,
        title=None,
        xlabel=None,
        ylabel=None,
        chunk_size=None,
        progress_callback=None,
    ):
        self._evaluate_if_needed(
            f_values,
            b_values,
            d,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        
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
        tie_index = None
        legend_label_map = legend_label_map or {}
        legend_color_map = legend_color_map or {}

        for i, func in enumerate(funcs):
            match_mask = self.valid_mask & (winner_count == 1) & winner_masks[i]
            if np.any(match_mask):
                mapped_grid[match_mask] = color_index
                labels.append(legend_label_map.get(func.display_name, func.display_name))
                colors.append(
                    legend_color_map.get(
                        func.display_name,
                        color_values[len(colors) % len(color_values)],
                    )
                )
                color_index += 1

        tied_mask = self.valid_mask & (winner_count > 1)
        if np.any(tied_mask):
            tie_index = color_index
            mapped_grid[tied_mask] = color_index
            labels.append(legend_label_map.get("Tie", "Tie"))
            colors.append(legend_color_map.get("Tie", "#b0b0b0"))

        if not labels:
            print(f"No finite {bound_type} winners to plot.")
            return

        plt.figure(figsize=plot_figure_size)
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

        handles = [
            Patch(facecolor=color, edgecolor='none', label=label)
            for index, (color, label) in enumerate(zip(colors, labels))
            if show_tie_in_legend or index != tie_index
        ]
        handles.extend(
            self._draw_overlay_polygon(
                overlay_polygon,
                facecolor=overlay_facecolor,
                alpha=overlay_alpha,
                edgecolor=overlay_edgecolor,
                label=overlay_label,
            )
        )
        legend = plt.legend(
            handles=handles,
            title=legend_title,
            loc=legend_loc,
            bbox_to_anchor=legend_bbox_to_anchor,
            frameon=True,
        )
        legend.get_frame().set_alpha(legend_framealpha)

        if xlabel is None and ylabel is None:
            self._apply_axes_labels()
        else:
            plt.xlabel(xlabel if xlabel is not None else r'$f = \mathrm{tr}(\rho F)$')
            plt.ylabel(ylabel if ylabel is not None else r'$b = \mathrm{tr}(\rho B)$')
        if title is None:
            plt.title(f'Best {self._title_prefix}{bound_type.capitalize()} Bound ($d = {d}$)')
        elif title:
            plt.title(title)
        if legend_bbox_to_anchor is None:
            plt.tight_layout()
        else:
            plt.tight_layout(rect=(0, 0, 0.82, 1))
        if filename:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved to {filename}")
        plt.show()

    def plot_all_bounds(
        self,
        f_values,
        b_values,
        d,
        filename=None,
        chunk_size=None,
        progress_callback=None,
    ):
        self._evaluate_if_needed(
            f_values,
            b_values,
            d,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        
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

        plt.figure(figsize=plot_figure_size)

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

    def plot_pairwise_differences(
        self,
        f_values,
        b_values,
        d,
        bound_type='upper',
        chunk_size=None,
        progress_callback=None,
    ):
        self._evaluate_if_needed(
            f_values,
            b_values,
            d,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        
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

    def plot_difference_heatmap(
        self,
        f_values,
        b_values,
        d,
        filename=None,
        overlay_polygon=None,
        overlay_facecolor="none",
        overlay_alpha=1.0,
        overlay_edgecolor="black",
        overlay_label=None,
        colorbar_label=r'Difference (Upper $-$ Lower)',
        colorbar_labelpad=None,
        title=None,
        xlabel=None,
        ylabel=None,
        nonnegative_tolerance=1e-10,
        output_size_px=None,
        save_dpi=300,
        chunk_size=None,
        progress_callback=None,
    ):
        self._evaluate_if_needed(
            f_values,
            b_values,
            d,
            chunk_size=chunk_size,
            progress_callback=progress_callback,
        )
        
        if not self.upper_results or not self.lower_results:
            print("Both upper and lower bounds are required for the difference plot.")
            return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            best_upper = np.nanmin(list(self.upper_results.values()), axis=0)
            best_lower = np.nanmax(list(self.lower_results.values()), axis=0)
            
        difference = best_upper - best_lower
        nearly_zero_negative = (difference < 0.0) & (difference >= -nonnegative_tolerance)
        difference[nearly_zero_negative] = 0.0

        if output_size_px is None:
            figure_size = plot_figure_size
        else:
            width_px, height_px = output_size_px
            figure_size = (width_px / float(save_dpi), height_px / float(save_dpi))
        plt.figure(figsize=figure_size, dpi=save_dpi)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            diff_min, diff_max = np.nanmin(difference), np.nanmax(difference)
        
        if diff_min >= 0:
            heatmap = plt.pcolormesh(
                self.F,
                self.B,
                difference,
                cmap='viridis',
                shading='auto',
                vmin=0.0,
                vmax=diff_max,
            )
        else:
            vmin = diff_min if diff_min < 0 else -1e-5
            vmax = diff_max if diff_max > 0 else 1e-5
            norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0., vmax=vmax)
            heatmap = plt.pcolormesh(self.F, self.B, difference, cmap='RdBu', shading='auto', norm=norm)

        colorbar = plt.colorbar(heatmap)
        if colorbar_labelpad is None:
            colorbar.set_label(colorbar_label)
        else:
            colorbar.set_label(colorbar_label, labelpad=colorbar_labelpad)
        self._draw_overlay_polygon(
            overlay_polygon,
            facecolor=overlay_facecolor,
            alpha=overlay_alpha,
            edgecolor=overlay_edgecolor,
            label=overlay_label,
        )
        if xlabel is None and ylabel is None:
            self._apply_axes_labels()
        else:
            plt.xlabel(xlabel if xlabel is not None else r'$f = \mathrm{tr}(\rho F)$')
            plt.ylabel(ylabel if ylabel is not None else r'$b = \mathrm{tr}(\rho B)$')

        if title is None:
            if diff_min >= 0:
                plt.title(f'{self._title_prefix}Gap Between Bounds ($d = {d}$)\n(All bounds strictly feasible)')
            else:
                plt.title(f'{self._title_prefix}Gap Between Bounds ($d = {d}$)\nPositive = Feasible, Negative = Infeasible')
        elif title:
            plt.title(title)
            
        plt.tight_layout()
        if filename:
            save_kwargs = {"dpi": save_dpi}
            if output_size_px is None:
                save_kwargs["bbox_inches"] = "tight"
            plt.savefig(filename, **save_kwargs)
            print(f"Saved to {filename}")
        plt.show()
        return difference
            
    def get_bound_values(self, name, f_values, b_values, d, chunk_size=None):
        self._evaluate_if_needed(f_values, b_values, d, chunk_size=chunk_size)

        all_results = {**self.upper_results, **self.lower_results}
        
        for func, values in all_results.items():
            if func.display_name == name or func.__name__ == name:
                return values
        
        available_names = [f.display_name for f in all_results.keys()]
        raise ValueError(f"Bound '{name}' not found. Available: {available_names}")
