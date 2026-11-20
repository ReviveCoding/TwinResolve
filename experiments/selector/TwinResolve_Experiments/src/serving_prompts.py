"""Matched charging audit requests with or without a long reusable prefix."""
def inputs(shared):
    common=('Use only evidence available before cutoff. Check reported energy, physical limits, '
            'session end time, and remaining queries before selecting the next operation. '
            'Mark missing observations, convert watt hours to kilowatt hours if needed, and stop '
            'when verification is complete. Return an action code. ')*3
    labels=['Alpha','Bravo','Charlie','Delta']
    return [('Station record '+common+f'Case {k}. ' if shared else f'{labels[k]} record '+common+'Case. ')+f'E={k%2} U={(k//2)%2}. Next:' for k in range(len(labels))]
