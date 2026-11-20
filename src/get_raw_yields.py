import argparse
import array
import io
import os
import sys
import tempfile
from multiprocessing import get_context, cpu_count
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # pylint: disable=wrong-import-position
import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ROOT
from ROOT import TFile, TH1, TH1D
# import tensorflow as tf
sys.path.append("./flareflyfitter/")
# from raw_yield_fitter import RawYieldFitter
sys.path.append(f"{os.path.dirname(os.path.abspath(__file__))}/../utils")
from utils import logger
ROOT.gROOT.SetBatch(True)
from raw_yields_utils import _init_worker, _merge_pdfs, _pars_of, _per_bin, _setup_fitter, _signal_labels

COMB_BKG = "Comb. bkg"
PDF_NAMES = ('fits', 'fit_residuals', 'mc_prefit', 'mc_prefit_residuals')


# Small helpers
def _plain(obj):
    '''Convert numpy scalars and containers to plain python objects (picklable, yaml friendly)'''
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, str):
        return obj
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def _fig(plot_output):
    '''Figure from the output of a flarefly plot function, which can be fig or (fig, axs) depending on the version'''
    return plot_output[0] if isinstance(plot_output, tuple) else plot_output


def _write_labelled_hist(name, entries):
    '''Write in the current ROOT directory a histogram with one labelled bin per (label, value, uncertainty)'''
    hist = TH1D(name, name, len(entries), 0, len(entries))
    for i_bin, (label, val, unc) in enumerate(entries, start=1):
        hist.GetXaxis().SetBinLabel(i_bin, label)
        hist.SetBinContent(i_bin, float(val))
        hist.SetBinError(i_bin, float(unc))
    hist.Write()


def _make_pdfs(fitter, ing):
    '''Plots of one pt bin as lists of PDF bytes (one entry per page), to be merged in multipage PDFs'''
    pdfs = {name: [] for name in PDF_NAMES}
    title = f"{ing['PtMin']} < $p_{{T}}$ < {ing['PtMax']} GeV/$c$"

    with tempfile.TemporaryDirectory() as tmp_dir:  # the fitter plot functions need a path
        # Fit and residuals: figures returned by the fitter
        for name, plot_output in (('fits', fitter.plot_fit(False, True, loc=["lower left", "upper left"],
                                                           path=f"{tmp_dir}/fit.pdf")),
                                  ('fit_residuals', fitter.plot_raw_residuals(f"{tmp_dir}/fit_residuals.pdf"))):
            fig = _fig(plot_output)
            fig.suptitle(title, fontsize=10)
            buffer = io.BytesIO()
            fig.savefig(buffer, format='pdf', dpi=300, bbox_inches="tight")
            plt.close(fig)
            pdfs[name].append(buffer.getvalue())

        # MC prefit: plots saved by the fitter in the temporary folder
        if ing['FixSgnFromMC']:
            fitter.plot_mc_prefit(False, True, loc=["lower left", "upper left"], path=tmp_dir)
            fitter.plot_raw_residuals_mc_prefit(path=f"{tmp_dir}/mc_prefit_residuals.pdf")
            for file_name in sorted(os.listdir(tmp_dir)):
                with open(f"{tmp_dir}/{file_name}", 'rb') as f:
                    pdfs['mc_prefit_residuals' if 'residuals' in file_name else 'mc_prefit'].append(f.read())
    return pdfs


def process_pt_bin(pt_str, ing):
    '''
        Single fit of the mass histogram of one pt bin, using only its ingredients dictionary.
        Returns the fit results and the plots (as PDF bytes) to be saved by the caller.
    '''
    logger(f"Fitting {pt_str}", "INFO")
    try:
        fitter = _setup_fitter(pt_str, ing)
        valid, converged = fitter.fit()
        fit_info, sgn_pars, sgn_uncs, bkg_pars, bkg_uncs = fitter.get_fit_info()
    except Exception as e:  # pylint: disable=broad-except
        logger(f"Fit failed for {pt_str}: {e}", "ERROR")
        return {'pt_str': pt_str, 'results': None, 'pdfs': {}}

    results = _plain({'pt_min': ing['PtMin'], 'pt_max': ing['PtMax'], 'valid': valid, 'converged': converged,
                      'fit_info': fit_info, 'signal_pars': sgn_pars, 'signal_pars_uncs': sgn_uncs,
                      'bkg_pars': bkg_pars, 'bkg_pars_uncs': bkg_uncs})
    try:
        pdfs = _make_pdfs(fitter, ing)
    except Exception as e:  # pylint: disable=broad-except
        logger(f"Could not make the plots of {pt_str}: {e}", "WARNING")
        pdfs = {}

    info = results['fit_info'][_signal_labels(results['fit_info'])[0]]
    logger(f"[{pt_str}] valid={valid} converged={converged} ry={info['ry']:.1f}+-{info['ry_unc']:.1f} "
           f"signif={info['signif']:.2f} sigma={info['sigma']:.4f} "
           f"chi2/ndf={results['fit_info']['chi2_over_ndf']:.2f}", "INFO")
    return {'pt_str': pt_str, 'results': results, 'pdfs': pdfs}


def _save_root(out_file_name, ptbins, fit_ingredients, fit_results):
    '''
        ROOT file with the summary histograms vs pt (raw yield, mean, sigma) and, for each pt bin,
        a directory with the mass histogram, the signal and background parameters and the raw yields
    '''
    titles = {'hRawYields': 'Raw yield', 'hMean': 'Mean (GeV/#it{c}^{2})', 'hSigma': 'Sigma (GeV/#it{c}^{2})'}
    edges = array.array('d', ptbins)
    summary = {}
    out_file = TFile.Open(out_file_name, "recreate")

    for i_pt, (pt_str, ing) in enumerate(fit_ingredients.items(), start=1):
        res = fit_results[pt_str]
        if res is None:  # failed fit
            continue
        out_file.mkdir(pt_str).cd()
        ing['proj_hist'].Clone('hMassData').Write()
        fit_info = res['fit_info']

        for i_sgn, label in enumerate(_signal_labels(fit_info)):
            pars, uncs = _pars_of(label, res['signal_pars']), _pars_of(label, res['signal_pars_uncs'])
            integral = (fit_info[label]['ry'], fit_info[label]['ry_unc'])
            mean, sigma = (pars['mu'], uncs['mu']), (pars['sigma'], uncs['sigma'])

            entries = [('integral', *integral), ('mean', *mean), ('sigma', *sigma)]
            entries += [(par, val, uncs[par]) for par, val in pars.items() if par not in ('mu', 'sigma', 'frac')]
            _write_labelled_hist('hist_signal_func' if i_sgn == 0 else f'hist_signal_func_{label}', entries)

            for name, (val, unc) in zip(titles, (integral, mean, sigma)):  # summary vs pt
                hist_name = name if i_sgn == 0 else f"{name}_{label}"
                if hist_name not in summary:
                    summary[hist_name] = TH1D(hist_name, f";#it{{p}}_{{T}} (GeV/#it{{c}});{titles[name]}",
                                              len(ptbins) - 1, edges)
                    summary[hist_name].SetDirectory(out_file)
                summary[hist_name].SetBinContent(i_pt, val)
                summary[hist_name].SetBinError(i_pt, unc)

        pars, uncs = _pars_of(COMB_BKG, res['bkg_pars']), _pars_of(COMB_BKG, res['bkg_pars_uncs'])
        _write_labelled_hist('hist_bkg_func', [(par, val, uncs[par]) for par, val in pars.items()])
        _write_labelled_hist('hist_raw_yields', [(label, fit_info[label]['ry'], fit_info[label]['ry_unc'])
                                                 for label in _signal_labels(fit_info)])

    out_file.cd()
    for hist in summary.values():
        hist.Write()
    out_file.Close()


# Ingredients and driver
def extract_fit_ingredients(cfg, cutset_cfg, proj_file):
    '''
        Create a dictionary including, for all pt bins, every detail
        of the fit configuration and the input histogram to be fitted
    '''
    cfg_ry = cfg['raw_yields']
    pt_bins = list(zip(cfg["ptbins"][:-1], cfg["ptbins"][1:]))
    fit_ingredients = {}

    # Config keys that can be a list with one entry per pt bin or a single value (None if missing)
    per_bin_keys = ['BkgFunc', 'SgnFunc', 'MassFitRanges', 'InclSecPeak', 'SgnFuncSecPeak', 'SgnFuncSecPeakLabel',
                    'Rebin', 'FixSgnFromMC', 'ParsFromFile']

    for i_pt_bin, (pt_min, pt_max) in enumerate(pt_bins):
        pt_str = f"pt_{int(pt_min*100)}_{int(pt_max*100)}"
        ing = {'PtMin': pt_min, 'PtMax': pt_max, 'Dmeson': cfg['Dmeson']}

        # Mass histogram, detached from the parent file
        hist = proj_file.Get(f"{pt_str}/hMassData")
        if not isinstance(hist, TH1):
            logger(f"Could not get histogram for pt bin {pt_str} from file, check the input file ... ", "ERROR")
            raise ValueError(f"Could not get histogram for pt bin {pt_str} from file, check the input file ... ")
        hist.SetDirectory(0)
        ing['proj_hist'] = hist

        # Fit functions, range, second peak, rebin, MC prefit and parameters from file
        for key in per_bin_keys:
            print(f"key: {key}")
            ing[key] = _per_bin(cfg_ry.get(key), i_pt_bin)
            print("success")
        ing['SgnFuncLabel'] = cfg_ry.get('SgnFuncLabel')  # None -> default label of the fitter for this particle
        ing['InitFitPars'] = cfg_ry.get('InitFitPars', [])  # settings with pt_ranges, not per bin
        ing['PtStrPrep'] = f"pt_{int(pt_min*10)}_{int(pt_max*10)}"  # naming of the pt-center outputs

        # Correlated background templates (also used for the MC prefit), selected with the cutset
        ing['corr_bkgs'] = cfg.get('corr_bkgs', None)
        ing['CorrBkgsDir'] = f"{cfg['outdir']}/corrbkgs/"
        ing['MCTemplFile'] = f"{ing['CorrBkgsDir']}/templs_{pt_str}.root"
        bkg, fd = cutset_cfg['ScoreBkg'], cutset_cfg['ScoreFD']
        ing['SelString'] = (f"fMlScore0 >= {bkg['min'][i_pt_bin]} && fMlScore0 < {bkg['max'][i_pt_bin]} && "
                            f"fMlScore1 >= {fd['min'][i_pt_bin]} && fMlScore1 < {fd['max'][i_pt_bin]} && "
                            f"fM >= {ing['MassFitRanges'][0]} && fM <= {ing['MassFitRanges'][1]}")

        ing['Minimizer'] = cfg_ry.get('Minimizer', 'flarefly')  # default to flarefly, can be overridden per bin

        fit_ingredients[pt_str] = ing

    return fit_ingredients


def fit_mass(cfg_file_name, cutset_file_name, proj_file_name, n_workers=1):

    with open(cfg_file_name, 'r') as cfg_file:
        cfg = yaml.safe_load(cfg_file)
    with open(cutset_file_name, 'r') as cutset_file:
        cutset_cfg = yaml.safe_load(cutset_file)

    # Central value or cut variation: all the outputs of a cutset share the same folder and suffix
    yields_dir = f"{cfg['outdir']}/yields_{cfg['suffix']}"
    if 'central' in os.path.basename(proj_file_name):
        out_dir, tag = yields_dir, 'central'
    else:
        out_dir, tag = f"{yields_dir}/cut_variation/raw_yields", f"{int(cutset_cfg['icutset']):02}"
    os.makedirs(out_dir, exist_ok=True)

    proj_file = TFile.Open(proj_file_name, 'read')
    fit_ingredients = extract_fit_ingredients(cfg, cutset_cfg, proj_file)
    proj_file.Close()

    # Fits, in parallel over the pt bins (the output order follows the pt bins)
    jobs = list(fit_ingredients.items())
    n_workers = max(1, min(n_workers, len(jobs)))
    tf_threads = max(1, cpu_count() // n_workers)
    if n_workers == 1:
        _init_worker(tf_threads)
        outputs = [process_pt_bin(*job) for job in jobs]
    else:
        # spawn: TensorFlow/zfit and ROOT are not fork-safe
        with get_context('spawn').Pool(n_workers, initializer=_init_worker, initargs=(tf_threads,)) as pool:
            outputs = pool.starmap(process_pt_bin, jobs)

    fit_results = {out['pt_str']: out['results'] for out in outputs}
    for pt_str, res in fit_results.items():
        if res is None or not (res['valid'] and res['converged']):
            logger(f"Fit of {pt_str} failed, not valid or not converged", "WARNING")

    # Outputs: ROOT file, yaml with all fit results, one multipage PDF per plot type
    _save_root(f"{out_dir}/raw_yields_{tag}.root", cfg['ptbins'], fit_ingredients, fit_results)
    with open(f"{out_dir}/fit_results_{tag}.yml", 'w') as f:
        yaml.dump({pt_str: res for pt_str, res in fit_results.items() if res}, f,
                  default_flow_style=False, sort_keys=False)
    for name in PDF_NAMES:
        pages = [page for out in outputs for page in out['pdfs'].get(name, [])]
        if pages:
            _merge_pdfs(pages, f"{out_dir}/{name}_{tag}.pdf")
    logger(f"Results saved in {out_dir} with suffix {tag}", "INFO")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Fit the mass spectra of all pt bins with flarefly/roofit')
    parser.add_argument('config_file', help='Path to the input configuration file')
    parser.add_argument('cutset_file', help='Path to the cutset file')
    parser.add_argument('proj_file', help='Path to the mass spectra file')
    parser.add_argument("--workers", "-w", type=int, default=1, help="number of workers")
    args = parser.parse_args()

    fit_mass(args.config_file, args.cutset_file, args.proj_file, args.workers)
