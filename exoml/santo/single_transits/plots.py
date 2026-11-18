"""
Plots of SANTO single-transit events.

The significance figure follows the EMLS null-distribution figure of SHERLOCK (same colours
and line styles: noise in reddish purple, the event in vermillion).
"""
import numpy as np

NOISE_COLOR = '#CC79A7'
MODEL_COLOR = '#D55E00'
REFERENCE_COLOR = '0.25'
THRESHOLD_STYLE = '-.'
REFERENCE_STYLE = ':'


def plot_event(time, flux, min_index, max_index, it_start, it_end, title, file, figsize=(14, 7)):
    """
    Light curve between ``min_index`` and ``max_index`` with the event cadences
    (``it_start:it_end``) in red.
    """
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 1, figsize=figsize, constrained_layout=True)
    fig.suptitle(title)
    oot = np.ones(max_index - min_index, dtype=bool)
    oot[it_start - min_index:it_end - min_index] = False
    window_time = time[min_index:max_index]
    window_flux = flux[min_index:max_index]
    axs.scatter(window_time[oot], window_flux[oot], color='blue')
    axs.scatter(window_time[~oot], window_flux[~oot], color='red')
    axs.set_xlabel("Time (TBJD)", size=30)
    axs.set_ylabel("Flux norm.", size=30)
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)


def characterization_title(name, characterized):
    result = characterized.result
    # events stopped before the significance (e.g. an incomplete transit) have no S/N values
    return (f"{name} T0={result['t0']:.4f} T14={result['duration_h']:.2f} h depth={result['depth_ppt']:.2f} ppt "
            f"S/N={result.get('snr', np.nan):.1f} S/N_red={result.get('snr_red', np.nan):.1f} "
            f"FAP={result.get('fap_upper', np.nan):.2g} N_false={result.get('expected_false', np.nan):.2g} "
            f"status={result['status']}")


def plot_significance(snr_max, result, file, title=None, expected_false_threshold=None):
    """
    Null S/N maxima of an event with their GEV fit (and the conservative Gumbel), the event
    S/N and, optionally, the S/N that gives ``expected_false_threshold`` false alarms in the
    light curve.

    ``result`` is a ``CharacterizedEvent.result`` (``snr``, ``gev_shape``, ``gev_loc``,
    ``gev_scale``, ``fap``, ``fap_upper``, ``fap_gumbel``, ``p_value``, ``expected_false``,
    ``n_trials``).
    """
    import matplotlib.pyplot as plt
    from scipy import stats
    nulls = np.asarray(snr_max, dtype=float)
    nulls = nulls[np.isfinite(nulls) & (nulls != 0)]
    if len(nulls) == 0:
        return
    snr = result['snr']
    gev = tuple(result.get(key, np.nan) for key in ('gev_shape', 'gev_loc', 'gev_scale'))
    fitted = all(np.isfinite(gev)) and gev[2] > 0
    threshold_snr = np.nan
    if fitted and expected_false_threshold is not None and result.get('n_trials', 0) > 0:
        threshold_snr = stats.genextreme.isf(min(expected_false_threshold / result['n_trials'], 1.0), *gev)
    upper = np.nanmax([snr, threshold_snr, np.max(nulls)]) * 1.1
    lower = np.min(nulls) - 0.1 * (upper - np.min(nulls))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(nulls, bins=20, density=True, color=NOISE_COLOR, alpha=0.35, edgecolor=NOISE_COLOR, linewidth=1,
            label=f"S/N of {len(nulls)} null searches")
    if fitted:
        grid = np.linspace(lower, upper, 400)
        ax.plot(grid, stats.genextreme.pdf(grid, *gev), color=NOISE_COLOR, linewidth=3, label="GEV fit")
        ax.plot(grid, stats.gumbel_r.pdf(grid, *stats.gumbel_r.fit(nulls)), color=NOISE_COLOR, linewidth=2,
                linestyle='--', label="Gumbel fit (conservative)")
    if np.isfinite(threshold_snr):
        ax.axvline(threshold_snr, color=NOISE_COLOR, linestyle=THRESHOLD_STYLE, linewidth=2.5,
                   label=f"S/N for {expected_false_threshold:g} false alarms (GEV fit): {threshold_snr:.1f}")
    ax.axvline(np.max(nulls), color=REFERENCE_COLOR, linestyle=REFERENCE_STYLE, linewidth=2.5,
               label=f"Largest null: {np.max(nulls):.1f}")
    ax.axvline(snr, color=MODEL_COLOR, linewidth=3.5, label=f"Event: S/N {snr:.1f}")
    ax.set_xlim(lower, upper)
    ax.set_xlabel("S/N")
    ax.set_ylabel("Probability density")
    upper_label = "Gumbel, beyond the GEV endpoint" if result.get('gev_beyond_endpoint') else "bootstrap upper"
    ax.set_title(title or (f"FAP {result.get('fap', np.nan):.2g} ({upper_label} {result.get('fap_upper', np.nan):.2g}, "
                           f"Gumbel {result.get('fap_gumbel', np.nan):.2g}, empirical {result.get('p_value', np.nan):.2g})"
                           f"\n{result.get('expected_false', np.nan):.2g} false alarms expected in "
                           f"{result.get('n_trials', np.nan):.0f} trials"), fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)


def plot_characterization(characterized, title, file):
    """
    Fit window (data, 50 bins, box + baseline model) and the period distributions (from the
    duration, impact parameter and star, and the part allowed by the data) of a
    ``characterization.CharacterizedEvent`` with a fit.
    """
    import matplotlib.pyplot as plt
    search = characterized.fit['search']
    periods, allowed = characterized.periods, characterized.allowed_periods
    fig, axs = plt.subplots(1, 2, figsize=(18, 6), constrained_layout=True, gridspec_kw={'width_ratios': [2, 1]})
    fig.suptitle(title)
    window_time, window_flux = search['window_time'], search['window_flux']
    axs[0].scatter(window_time, window_flux, s=4, color='steelblue', label='data')
    edges = np.linspace(window_time.min(), window_time.max(), 51)
    bins = np.digitize(window_time, edges)
    binned = [(window_time[bins == b].mean(), window_flux[bins == b].mean()) for b in np.unique(bins)]
    axs[0].scatter(*zip(*binned), color='darkorange', s=30, label='binned (50 bins)')
    order = np.argsort(window_time)
    axs[0].plot(window_time[order], search['model'][order], color='red', label='box + baseline')
    axs[0].set_xlabel('Time (BTJD)')
    axs[0].set_ylabel('Relative flux')
    axs[0].legend()
    periods = periods[np.isfinite(periods) & (periods > 0)]
    allowed = allowed[np.isfinite(allowed) & (allowed > 0)]
    if len(periods) > 0:
        # periods below 0.01 d (unphysical stars) or all equal still need increasing bin edges
        low = max(np.min(periods), 1e-2)
        bins = np.geomspace(low, max(np.max(periods), 1.01 * low), 60)
        axs[1].hist(periods, bins=bins, color='lightgray', label='duration + b + star')
        if len(allowed) > 0:
            axs[1].hist(allowed, bins=bins, color='seagreen', label='allowed by the data')
        axs[1].set_xscale('log')
        axs[1].set_xlabel('Period (d)')
        axs[1].legend()
    else:
        axs[1].set_axis_off()
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)


def plot_auxiliary(time, flux, auxiliary, result, file, title=None, window_durations=4.0):
    """
    Vetting figure of the auxiliary series around a fitted event (see
    ``vetting.vet_auxiliary``): the flux with the background inverted on top (they overlap
    when the background makes the dip), the centroids and the pointing, each relative to its
    median in the window, with the fitted transit shaded and the p values in the legends.

    ``auxiliary`` is ``{name: (time, values)}`` (``vetting.auxiliary_from_lc_data``) and
    ``result`` a ``CharacterizedEvent.result`` with ``t0``, ``duration_h``, ``flags`` and the
    ``<name>_p`` columns.
    """
    import matplotlib.pyplot as plt
    t0, duration = result['t0'], result['duration_h'] / 24
    half_window = window_durations * duration

    def window(series_time, values):
        series_time, values = np.asarray(series_time, dtype=float), np.asarray(values, dtype=float)
        inside = (np.abs(series_time - t0) <= half_window) & np.isfinite(values)
        return series_time[inside], values[inside] - np.median(values[inside]) if np.any(inside) else values[inside]

    def p_label(name):
        value = result.get(f"{name}_p", np.nan)
        return f"{name} (p={value:.2g})" if np.isfinite(value) else name
    panels = [('Flux', [('flux', (time, flux), '#0072B2', 'flux')]),
              ('Centroid (px)', [(name, auxiliary.get(name), color, p_label(name))
                                 for name, color in (('centroids_x', '#009E73'), ('centroids_y', '#CC79A7'))]),
              ('Pointing (px)', [(name, auxiliary.get(name), color, p_label(name))
                                 for name, color in (('motion_x', '#E69F00'), ('motion_y', '#56B4E9'))])]
    if 'background_flux' in auxiliary:
        background_time, background = auxiliary['background_flux']
        panels[0][1].append(('background_flux', (background_time, -np.asarray(background, dtype=float)), '#D55E00',
                             f"- background / median flux ({p_label('background_flux')})"))
    fig, axs = plt.subplots(len(panels), 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for ax, (ylabel, series, ) in zip(axs, panels):
        for name, data, color, label in series:
            if data is None:
                continue
            series_time, values = window(*data)
            ax.plot(series_time, values, '.', ms=3, color=color, label=label)
        ax.axvspan(t0 - duration / 2, t0 + duration / 2, color='0.88', zorder=0)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8, loc='best')
    axs[-1].set_xlabel('Time (BTJD)')
    flags = result.get('flags') if isinstance(result.get('flags'), str) else ''
    fig.suptitle(title or f"T0={t0:.4f} T14={result['duration_h']:.2f} h  {flags}", fontsize=11)
    plt.savefig(file, bbox_inches='tight')
    plt.close(fig)
