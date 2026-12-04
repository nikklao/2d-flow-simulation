"""Read and write named presets as a small JSON file."""
import json
from pathlib import Path


def load_presets(path):
    path = Path(path)
    if not path.exists():
        return {}
    presets = json.loads(path.read_text())
    if not isinstance(presets, dict):
        raise ValueError('The presets file must contain named settings.')
    for name, settings in presets.items():
        if not name.strip() or name.casefold() == 'preset 1' or not isinstance(settings, dict):
            raise ValueError('The presets file contains an invalid preset.')
        for key in ('points', 'cpus'):
            value = settings.get(key)
            minimum = 3 if key == 'points' else 1
            # Qt sliders and menus use 32-bit integer values.
            if type(value) is not int or not minimum <= value <= 2147483647:
                raise ValueError(f'Invalid {key} in preset "{name}".')
        if settings.get('simulation') not in ('steady', 'unsteady', 'pitching'):
            raise ValueError(f'Invalid simulation in preset "{name}".')
        for key, minimum, maximum in (('velocity', 0.01, 1000.0), ('angle_of_attack', -90.0, 90.0)):
            value = settings.get(key)
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                raise ValueError(f'Invalid {key} in preset "{name}".')
    return presets


def save_presets(path, presets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace the file only after the new contents have been written successfully.
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(presets, indent=2) + '\n')
    temporary.replace(path)
