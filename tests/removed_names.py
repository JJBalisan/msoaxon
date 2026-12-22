"""The names msoaxon 2.0.0 has removed, each with what replaces it (#323).

Shared by test_removed_names.py and test_docs.py. 1.x warned
DeprecationWarning for one minor release before they went; the migration
guide gives each one's new call.
"""

# old name -> its new name
GONE = {
    "_dispatch.run_model": "msoaxon.run",
    "resonance.sample_times": "resonance.impedance_times",
    "resonance.impedance": "resonance.soma_impedance",
    "resonance.sine_threshold": "resonance.sine_threshold_current",
    "resonance.epsg_train": "resonance.epsg_train_events",
    "resonance.epsg_train_threshold": (
        "resonance.epsg_train_threshold_conductance"
    ),
    "resonance.scan": "resonance.best_frequency",
    "resonance.subthreshold": "resonance.subthreshold_resonance_scan",
    "resonance.spike_resonance": "resonance.spike_resonance_scan",
    "resonance.epsg_resonance": "resonance.epsg_resonance_scan",
    "threshold.binary_search": "threshold.halving_threshold",
    "somatic.fires": "somatic.step_fires",
    "somatic.response": "somatic.step_response",
    "somatic.rheobase": "somatic.rheobase_current",
    "somatic.spike_amplitude": "somatic.ap_amplitude",
    "measure.passive_step": "measure.passive_response",
    "measure.soma_on_grid": "measure.soma_voltage",
    "measure.curve_summary": "measure.tuning_summary",
    "measure.train_rin": "measure.train_resistance",
    "initiation.find_spikes": "initiation.spike_sites",
    "initiation.group_fractions": "initiation.site_fractions",
    "initiation.sustained_input": "initiation.initiation_fractions",
    "coincidence.threshold": "coincidence.coincident_threshold",
    "coincidence.calibrate_gna2": "coincidence.calibrated_gna2",
    "coincidence.threshold_curve": "coincidence.coincident_threshold_curve",
    "coincidence.half_width": "coincidence.threshold_curve_width",
    "coincidence.window": "coincidence.coincidence_window",
    "coincidence.best_delay": "coincidence.lowest_threshold",
    "coincidence.window_edges": "coincidence.coincidence_window_edges",
    "coincidence.trial_spikes": "coincidence.spiking_trials",
    "coincidence.probability_trials": "coincidence.spike_probability",
    "coincidence.spike_height": "coincidence.axon_spike_height",
    "coincidence.resolve_criterion": "coincidence.spike_criterion",
    "coincidence.bilateral_probability": (
        "coincidence.bilateral_spike_probability"
    ),
    "coincidence.fibre_window_trials": "coincidence.fibre_window",
    "coincidence.itd_sweep": "coincidence.itd_tuning",
    "coincidence.prepulse_thresholds": (
        "coincidence.prepulse_coincident_thresholds"
    ),
}
