def span(minutes: float, full: bool = False) -> str:
    if minutes == 60:
        return "the full hour" if full else "the hour"
    if minutes % 60 == 0:
        return f"all {minutes / 60:g} hours"
    return f"all {minutes:g} minutes"
