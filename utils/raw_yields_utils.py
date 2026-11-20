import io
import os
import sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # pylint: disable=wrong-import-position

import ROOT
from ROOT import TFile, TH1, gROOT
gROOT.SetBatch(True)
TH1.AddDirectory(False)

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)
sys.path.append(f"{script_dir}/../flareflyfitter")
from raw_yield_fitter import RawYieldFitter
sys.path.append(f"{script_dir}/../utils")
from utils import logger
import tensorflow as tf
from pypdf import PdfReader, PdfWriter

COMB_BKG = "Comb. bkg"

def _init_worker(n_threads):
    '''Limit TensorFlow (zfit) threads so that parallel workers do not oversubscribe the CPUs'''
    tf.config.threading.set_intra_op_parallelism_threads(n_threads)
    tf.config.threading.set_inter_op_parallelism_threads(n_threads)

# Outputs
def _merge_pdfs(pages, path):
    '''Merge PDF pages (bytes) in a multipage PDF'''
    writer = PdfWriter()
    for page in pages:
        writer.append(PdfReader(io.BytesIO(page)))
    with open(path, 'wb') as f:
        writer.write(f)

def _pars_of(label, pars):
    '''Parameters of one fit component, from the "<par>_<label>" keys returned by get_fit_info'''
    return {k[:-len(label) - 1]: v for k, v in pars.items() if k.endswith(f"_{label}")}

def _per_bin(value, i_pt_bin):
    '''Entry of the pt bin if the config value is a list, the value itself otherwise'''
    return value[i_pt_bin] if isinstance(value, list) else value

def _signal_labels(fit_info):
    '''Labels of the signal functions in fit_info, main signal first'''
    return [label for label, val in fit_info.items() if isinstance(val, dict)]

def _get_fit_pars(pt_str, ing):
    '''Dictionary with the initial and fixed signal parameters of one pt bin'''
    pars = {'init_pars_sgn': [], 'fix_pars_sgn': []}

    # From the config: a parameter with min == max is fixed
    pt_center = 0.5 * (ing['PtMin'] + ing['PtMax'])
    for setting in ing['InitFitPars']:
        if not any(low < pt_center < high for low, high in setting["pt_ranges"]):
            continue
        for par in setting["pars"]:
            for par_name, (val, low, high, i_sgn) in par.items():
                pars['fix_pars_sgn' if low == high else 'init_pars_sgn'].append((i_sgn, par_name, val, [low, high]))
        break

    # From a previous fit: fix all parameters but integral, mean and sigma
    if ing['ParsFromFile']:
        logger(f"Fixing signal parameters from {ing['ParsFromFile']} for {pt_str}", "INFO")
        try:
            par_file = TFile.Open(ing['ParsFromFile'], 'r')
            for pt_name in (pt_str, ing['PtStrPrep']):  # naming of this script, naming of the pt-center one
                histo = par_file.Get(f"{pt_name}/hist_signal_func")
                if isinstance(histo, TH1):
                    break
            histo.SetDirectory(0)
            par_file.Close()
            for i_bin in range(4, histo.GetNbinsX() + 1):
                label, val = histo.GetXaxis().GetBinLabel(i_bin), histo.GetBinContent(i_bin)
                pars['fix_pars_sgn'].append((0, label, val, [val, val]))
        except Exception as e:  # pylint: disable=broad-except
            logger(f"Could not fix signal parameters from {ing['ParsFromFile']}: {e}", "ERROR")

    return {k: v for k, v in pars.items() if v}

def _setup_fitter(pt_str, ing):
    '''Create the fitter of one pt bin from its ingredients, ready to fit (MC prefit included)'''
    dmeson = ing['Dmeson']
    fitter = RawYieldFitter(dmeson, ing['PtMin'], ing['PtMax'], pt_str, ing['Minimizer'], verbose=True)
    fitter.set_fit_range(*ing['MassFitRanges'])

    if ing.get('FitName') is not None:
        fitter.set_name(ing['FitName'])

    fitter.add_bkg_func(ing['BkgFunc'], COMB_BKG)
    # the signal label must match the channel name of the templates
    fitter.add_sgn_func(ing['SgnFunc'], ing['SgnFuncLabel'] or fitter.sgn_main_label, dmeson)
    if ing['InclSecPeak']:
        fitter.add_sgn_func(ing['SgnFuncSecPeak'], ing['SgnFuncSecPeakLabel'], 'Dplus' if dmeson == 'Ds' else 'Dstar')

    fitter.set_data_to_fit_hist(ing['proj_hist'])
    if ing['Rebin']:
        fitter.set_rebin(ing['Rebin'])
    if ing['corr_bkgs']:
        fitter.add_corr_bkgs(ing['corr_bkgs'], ing['CorrBkgsDir'], ing['SelString'], ing['PtMin'], ing['PtMax'])
    fitter.setup()

    # Prefit of the MC prompt-enhanced sample to fix the signal tails
    if ing.get('MCResults') is not None:
        fitter.set_mc_pars(ing['MCResults'])
    else:
        if ing['FixSgnFromMC']:
            fitter.set_fix_sgn_to_mc_prefit(True)
            fitter.prefit_mc(ing['MCTemplFile'])

    # Initial / fixed parameters, from the config and from file
    pars = _get_fit_pars(pt_str, ing)
    if pars:
        fitter.set_fit_pars_from_config(pars)
    return fitter
