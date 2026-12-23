def keep_last(tokens, limit):
    """Оставить не больше limit последних токенов."""
    if limit < 0:
        raise ValueError("negative limit")
    if limit == 0:
        return []
    return tokens[-limit:]
