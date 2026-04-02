# sanity_check_episodes.py
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def pick_side_cols(df, side):
    if side == 'left':
        pref = 'left'
        other = 'right'
    else:
        pref = 'right'
        other = 'left'
    cols = {
        'f_ttc' : f'{pref}Preceding_TTC',
        'r_ttc' : f'{pref}Following_TTC',
        'f_dhw' : f'{pref}Preceding_DHW',
        'r_dhw' : f'{pref}Following_DHW',
        'f_v'   : f'{pref}Preceding_V',
        'r_v'   : f'{pref}Following_V',
        'has_f' : f'has_{pref}_preceding',
        'has_r' : f'has_{pref}_following',
        'c_v'   : 'precedingXVelocity',
    }
    return cols

def build_side_arrays(epi):
    """为每行挑选 side 对应的列，组装 f/r 的 TTC/DHW 与 Δv"""
    cols = pick_side_cols(epi, epi['side'])
    f_ttc = epi[cols['f_ttc']] if epi[cols['has_f']] else np.nan
    r_ttc = epi[cols['r_ttc']] if epi[cols['has_r']] else np.nan
    f_dhw = epi[cols['f_dhw']] if epi[cols['has_f']] else np.nan
    r_dhw = epi[cols['r_dhw']] if epi[cols['has_r']] else np.nan
    vf    = epi[cols['f_v']]   if epi[cols['has_f']] else np.nan
    vc    = epi[cols['c_v']]
    dv    = vf - vc  # 机会质量近似：t0时刻的 v_f - v_c
    return f_ttc, r_ttc, f_dhw, r_dhw, dv

def main(args):
    df = pd.read_csv(args.csv)
    print(f"[INFO] Loaded {len(df)} episodes from {args.csv}")

    print("By side:", df['side'].value_counts(dropna=False).to_dict())
    print("y_e counts:", df['y_e'].value_counts(dropna=False).to_dict())
    print("y_o counts:", df['y_o'].value_counts(dropna=False).to_dict())
    print("danger_flag (old):", df['danger_flag'].value_counts(dropna=False).to_dict())

    arr = [build_side_arrays(row) for _, row in df.iterrows()]
    f_ttc = pd.Series([a[0] for a in arr], dtype='float64')
    r_ttc = pd.Series([a[1] for a in arr], dtype='float64')
    f_dhw = pd.Series([a[2] for a in arr], dtype='float64')
    r_dhw = pd.Series([a[3] for a in arr], dtype='float64')
    dv_fc = pd.Series([a[4] for a in arr], dtype='float64')

    tau = args.tau
    dhw_th = args.dhw
    ttc_pos_small = ((f_ttc > 0) & (f_ttc < tau)) | ((r_ttc > 0) & (r_ttc < tau))
    dhw_too_small = ((f_dhw < dhw_th) & (f_dhw.notna())) | ((r_dhw < dhw_th) & (r_dhw.notna()))
    danger_new = (ttc_pos_small | dhw_too_small).astype(int)

    print(f"\n[Danger check] threshold: TTC in (0,{tau}) or DHW<{dhw_th}")
    print("danger_new:", danger_new.value_counts(dropna=False).to_dict())
    print("Old vs New cross-tab:")
    print(pd.crosstab(df['danger_flag'], danger_new, rownames=['old'], colnames=['new']))

    dv_clean = dv_fc.dropna()
    if not dv_clean.empty:
        qs = dv_clean.quantile([0.1,0.25,0.5,0.75,0.9]).to_dict()
        print("\nΔv = v_f - v_c quantiles:", {k: round(v,3) for k,v in qs.items()})
        print("Δv < 0.5 proportion:", round((dv_clean < 0.5).mean(),3))
        print("Δv < 1.0 proportion:", round((dv_clean < 1.0).mean(),3))
    else:
        print("\nΔv empty (no preceding on target side).")

    os.makedirs(args.out_dir, exist_ok=True)

    plt.figure(figsize=(9,4))
    bins = np.linspace(-5, 15, 50)
    plt.hist(f_ttc.dropna(), bins=bins, alpha=0.6, label='front TTC (chosen side)')
    plt.hist(r_ttc.dropna(), bins=bins, alpha=0.6, label='rear TTC (chosen side)')
    plt.axvline(0, color='k', linestyle='--', linewidth=1)
    plt.axvline(tau, color='r', linestyle='--', linewidth=1, label=f'tau={tau}s')
    plt.xlabel('TTC (s)'); plt.ylabel('count'); plt.legend(); plt.tight_layout()
    ttc_png = os.path.join(args.out_dir, 'hist_ttc.png')
    plt.savefig(ttc_png, dpi=150)
    plt.close()
    print(f"[OK] saved {ttc_png}")

    plt.figure(figsize=(6,4))
    bins = np.linspace(-5, 5, 50)
    plt.hist(dv_clean, bins=bins, alpha=0.8)
    plt.axvline(args.dv_mark, color='r', linestyle='--', linewidth=1, label=f'mark={args.dv_mark} m/s')
    plt.xlabel('Δv = v_f - v_c (m/s)'); plt.ylabel('count'); plt.legend(); plt.tight_layout()
    dv_png = os.path.join(args.out_dir, 'hist_dv.png')
    plt.savefig(dv_png, dpi=150)
    plt.close()
    print(f"[OK] saved {dv_png}")

    plt.figure(figsize=(5,4))
    yoc = df['y_o'].value_counts().sort_index()
    yoc.plot(kind='bar')
    plt.xlabel('y_o (-1 unknown, 0 NotYield, 1 Yield)'); plt.ylabel('count'); plt.tight_layout()
    yo_png = os.path.join(args.out_dir, 'bar_y_o.png')
    plt.savefig(yo_png, dpi=150)
    plt.close()
    print(f"[OK] saved {yo_png}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True, help='episodes csv path, e.g., dataN/i-80/lc_game-0500-0515.csv')
    ap.add_argument('--out_dir', default='qc_plots', help='directory to save plots')
    ap.add_argument('--tau', type=float, default=0.8, help='danger TTC threshold (only positive TTC considered)')
    ap.add_argument('--dhw', type=float, default=1.5, help='danger DHW threshold (meters)')
    ap.add_argument('--dv_mark', type=float, default=1.0, help='a reference vertical line for Δv plot')
    args = ap.parse_args()
    main(args)
