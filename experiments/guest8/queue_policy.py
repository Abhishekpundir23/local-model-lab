"""Route a single user's already pending independent prompts to one or two slots."""
if __package__:
    from .work_reuse import prefix, schedule
else:
    from work_reuse import prefix, schedule

MIN_PREFIX = 128


def assign(inputs, arm):
    """Only prompt IDs are visible. No predicted output or unsubmitted request enters."""
    if arm not in ("fifo", "grouped", "lru", "ahead"):
        raise ValueError("Unknown scheduling policy")
    if not inputs:
        return []
    if arm in ("fifo", "grouped"):
        return [(key, 0) for key in schedule(inputs, arm)]

    keys = list(inputs)
    slots = [(), ()]
    last = [-1, -1]
    result = []
    for index, key in enumerate(keys):
        current = inputs[key]
        shared = [prefix(current, held) for held in slots]
        if max(shared) >= MIN_PREFIX:
            # Prefer the best match. A tie keeps the more recent slot.
            chosen = max(range(2), key=lambda j: (shared[j], last[j]))
        else:
            def cost(j):
                # On a miss, preserve the prefix with the most remaining use.
                # Matching lengths proxy for checkpoint value, not guaranteed hits.
                longest = 0
                if arm == "ahead":
                    longest = max((prefix(slots[j], inputs[k]) for k in keys[index + 1:]), default=0)
                return (longest if longest >= MIN_PREFIX else 0, last[j], j)

            chosen = min(range(2), key=cost)
        result.append((key, chosen))
        slots[chosen], last[chosen] = current, index
    return result
