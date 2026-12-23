def merge(ids, pair, new_id):
    """Заменить все вхождения pair на new_id: слева направо, без перекрытий."""
    out, i = [], 0
    while i < len(ids):
        if i+1 < len(ids) and (ids[i] == pair[0] and ids[i+1] == pair[1]):
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
