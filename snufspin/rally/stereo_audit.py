def replace(row, path):
    return dict(
        row, samples=[{"time_s": row["frame_times_s"][i], "pixel": path[i]} for i in sorted(path)]
    )
