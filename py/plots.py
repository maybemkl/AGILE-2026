import datetime

def plot_builddate_by_flag(records, min_n=2, figsize=(14, 10), filename='builddate_by_flag'):
    current_year = datetime.datetime.now().year
    rows = []
    for r in records:
        year = r.get('buildDate')
        if not year:
            continue
        try:
            year = int(year)
        except (ValueError, TypeError):
            continue
        age = current_year - year
        for f in (r.get('flag') or []):
            rows.append({'flag': f.upper(), 'age': age})

    df = pd.DataFrame(rows)
    counts = df.groupby('flag')['age'].count()
    valid  = counts[counts >= min_n].index
    df     = df[df['flag'].isin(valid)]

    # Order by median age (youngest first)
    order   = df.groupby('flag')['age'].median().sort_values().index
    grouped = [df[df['flag'] == f]['age'].values for f in order]

    fig, ax = plt.subplots(figsize=figsize, facecolor='white')

    ax.boxplot(
        grouped,
        vert=False,
        patch_artist=True,
        labels=order,
        widths=0.5,
        flierprops=dict(marker='o', markersize=6, alpha=0.6,
                        markerfacecolor='#9ecae1', markeredgecolor='#2171b5',
                        markeredgewidth=0.8),
        medianprops=dict(color='#1a1a2e', linewidth=2),
        boxprops=dict(facecolor='#dadaeb', edgecolor='#aaaaaa', linewidth=0.8),
        whiskerprops=dict(color='#aaaaaa', linewidth=0.8),
        capprops=dict(color='#aaaaaa', linewidth=0.8),
    )

    for i, vals in enumerate(grouped, start=1):
        ax.scatter(np.mean(vals), i, marker='D', color='#f4a836',
                   s=50, zorder=5, label='Mean' if i == 1 else '')

    ax.set_xlabel('Vessel age (years)', fontsize=20)
    ax.set_ylabel('Flag', fontsize=20)
    ax.set_title('Vessel age distribution by current flag',
                 fontsize=28, fontweight='bold', fontfamily='monospace', color='#1a1a2e')
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor='#dadaeb', edgecolor='#aaaaaa', label='IQR (25th–75th percentile)'),
        Line2D([0], [0], color='#aaaaaa', linewidth=1.5, label='Whiskers (min–max excl. outliers)'),
        Line2D([0], [0], color='#1a1a2e', linewidth=2, label='Median'),
        plt.scatter([], [], marker='D', color='#f4a836', s=50, label='Mean'),
        plt.scatter([], [], marker='o', color='#9ecae1', alpha=0.4, s=20, label='Outliers'),
    ]
    ax.legend(handles=legend_handles, fontsize=16, framealpha=0.9,
              edgecolor='#cccccc', loc='lower right')
    ax.tick_params(labelsize=16)
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    for i, (flag, vals) in enumerate(zip(order, grouped), start=1):
        ax.text(ax.get_xlim()[0], i, f'  n={len(vals)}',
                va='center', fontsize=14, color='#888888', fontfamily='monospace')

    plt.tight_layout()
    plt.savefig(f'../figs/{filename}.png', dpi=200, bbox_inches='tight',
                pad_inches=0, facecolor='white')
    plt.show()

plot_builddate_by_flag(list(past_to_present_flags.values()), min_n=10)