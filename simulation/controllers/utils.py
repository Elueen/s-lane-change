

def lane_change_gate(lane_index, total_lanes, left_info, right_info,
                     ttc_front_th=2.0, ttc_back_th=2.0,
                     dhw_front_th=8.0, dhw_back_th=8.0):
    left_feasible = False
    right_feasible = False

    if total_lanes is not None and lane_index + 1 < total_lanes:
        lf_ttc = left_info["preceding_TTC"]
        lf_dhw = left_info["preceding_DHW"]
        lb_ttc = left_info["following_TTC"]
        lb_dhw = left_info["following_DHW"]

        front_ok = (lf_ttc is None or lf_ttc > ttc_front_th) and (lf_dhw is None or lf_dhw > dhw_front_th)
        back_ok  = (lb_ttc is None or lb_ttc > ttc_back_th)  and (lb_dhw is None or lb_dhw > dhw_back_th)
        left_feasible = front_ok and back_ok

    if total_lanes is not None and lane_index - 1 >= 0:
        rf_ttc = right_info["preceding_TTC"]
        rf_dhw = right_info["preceding_DHW"]
        rb_ttc = right_info["following_TTC"]
        rb_dhw = right_info["following_DHW"]

        front_ok = (rf_ttc is None or rf_ttc > ttc_front_th) and (rf_dhw is None or rf_dhw > dhw_front_th)
        back_ok  = (rb_ttc is None or rb_ttc > ttc_back_th)  and (rb_dhw is None or rb_dhw > dhw_back_th)
        right_feasible = front_ok and back_ok

    if left_feasible:
        return lane_index + 1
    if right_feasible:
        return lane_index - 1
    return None
