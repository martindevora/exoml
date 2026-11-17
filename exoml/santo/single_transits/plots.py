"""
Plots of SANTO single-transit events.
"""
import numpy as np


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
    return (f"{name} T0={result['t0']:.4f} T14={result['duration_h']:.2f} h depth={result['depth_ppt']:.2f} ppt "
            f"S/N={result['snr']:.1f} S/N_red={result['snr_red']:.1f} p={result['p_value']:.3f} "
            f"status={result['status']}")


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
