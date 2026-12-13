def progress(elapsed, duration):
    return max(0.0, min(1.0, elapsed / duration))


def smooth_progress(elapsed, duration):
    fraction = progress(elapsed, duration)
    return fraction * fraction * (3 - 2 * fraction)
