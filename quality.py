"""Timing assessment for the known free-running Uno R3 capture firmware.

An ADC conversion clock and the time its interrupt is serviced are different.
Endpoint accounting supplements the deliberately conservative callback alarm.
This is an internal-clock consistency check, not external clock calibration.
"""
def assess_timing(info,end,timing):
    result={'method':'free_running_adc_endpoint_accounting_v2',
            'capture_timing_check_ok':False,'warning':'','reason':''}
    if not end or not timing:
        result['reason']='The capture lacks its final conversion or callback-timing record.'
        return result
    if (info.get('fw') not in ('hmr-1.0','hmr-2.0','hmr-3.0','hmr-4.0') or info.get('cpu_hz')!=16000000
            or info.get('adc_prescaler')!=64 or info.get('adc_cycles')!=13):
        result['reason']='This timing assessment does not cover the connected acquisition mode.'
        return result
    n=end['total']
    if n<2:
        result['reason']='Too few samples to assess conversion timing.'
        return result
    period_us=1e6*info['adc_prescaler']*info['adc_cycles']/info['cpu_hz']
    # micros uses 64 CPU clocks per tick on this AVR core (4 us at 16 MHz).
    quantum_us=64e6/info['cpu_hz']
    guard=2*quantum_us
    elapsed=end['first_delay_us']+end['duration_us']
    excess=elapsed-n*period_us
    # captureStartUs is taken BEFORE enabling free running. With a discarded
    # initial conversion, the nth conversion cannot finish before n periods.
    # Leave two micros ticks of margin at either accounting boundary.
    counted=(-guard<=excess<period_us-guard)
    gap_ok=(0<timing['max_callback_gap_us']<2*period_us)
    result.update(sample_period_us=period_us,clock_tick_us=quantum_us,
                  last_callback_elapsed_us=elapsed,nominal_counted_duration_us=n*period_us,
                  endpoint_excess_us=excess,endpoint_guard_us=guard,
                  conversion_count_consistency_ok=counted,
                  max_gap_less_than_two_periods=gap_ok,
                  late_callback_count=timing['late_callbacks'],
                  max_callback_gap_us=timing['max_callback_gap_us'])
    result['capture_timing_check_ok']=bool(counted and gap_ok)
    if not counted:
        result['reason']='Conversion counts and elapsed time do not exclude skipped ADC conversions.'
    elif not gap_ok:
        result['reason']='A callback gap reaches two conversion periods or its timing record is invalid.'
    elif timing['late_callbacks']:
        result['warning']=('Small callback-service delays were detected, but ADC conversion counts '
                           'and elapsed time are consistent. Plots are available for initial review.')
    return result
