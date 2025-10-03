# nice example:
# python3 glitcher.py test-woman.mp3 audio_results/glitched8.wav  --blend replace  --num-bursts 1 --burst-length 1 --intensity 0.35 --spread --spread-growth 1 --freeze-repeats 1 --section middle --visualize bars --normalize
# @author: @pathetiq

import argparse
import random
import numpy as np
from pydub import AudioSegment
from rich.console import Console
from rich.text import Text

console = Console()

# ==== DSP Helpers ====
def change_speed(sound, speed=1.0):
    new_frame_rate = int(sound.frame_rate * speed)
    warped = sound._spawn(sound.raw_data, overrides={'frame_rate': new_frame_rate})
    return warped.set_frame_rate(sound.frame_rate)

def apply_distortion(chunk, gain=15):
    samples = np.array(chunk.get_array_of_samples()).astype(np.float32)
    max_val = np.iinfo(chunk.array_type).max
    min_val = np.iinfo(chunk.array_type).min
    samples *= (10 ** (gain / 20))
    samples = np.clip(samples, min_val, max_val)
    distorted = samples.astype(chunk.array_type)
    return chunk._spawn(distorted.tobytes())

def apply_phaser(chunk, delay_ms=5):
    delay = AudioSegment.silent(duration=delay_ms)
    delayed = delay + chunk - 6
    return chunk.overlay(delayed)

def apply_ringmod(chunk, freq=400):
    samples = np.array(chunk.get_array_of_samples()).astype(np.float32)
    sr = chunk.frame_rate
    t = np.arange(len(samples)) / sr
    mod = np.sin(2 * np.pi * freq * t)
    samples = samples * mod
    samples = np.clip(samples, np.iinfo(chunk.array_type).min, np.iinfo(chunk.array_type).max)
    return chunk._spawn(samples.astype(chunk.array_type).tobytes())

def apply_freeze(chunk, repeats=10):
    return chunk * repeats

def apply_spectral_glitch(chunk, band="random"):
    low = chunk.low_pass_filter(300)
    mid = chunk.high_pass_filter(300).low_pass_filter(3000)
    high = chunk.high_pass_filter(3000)

    choice = random.choice(["low", "mid", "high"]) if band == "random" else band

    if choice == "low":
        low = low.reverse()
    elif choice == "mid":
        mid = apply_distortion(mid, gain=10)
    elif choice == "high":
        high = change_speed(high, 1.5)

    return low.overlay(mid).overlay(high)

def normalize_to_match(original, glitched):
    """Normalize glitched audio to match original loudness."""
    if glitched.dBFS == float("-inf"):  # silence case
        return glitched
    diff = original.dBFS - glitched.dBFS
    return glitched.apply_gain(diff)

# ==== Visualization Helpers ====
def visualize_glitch_bars(transformations, total_slices, width=40):
    effect_colors = {
        "reverse": "red", "stutter": "blue", "speed": "orange1",
        "phaser": "green", "distortion": "purple", "ringmod": "yellow",
        "freeze": "cyan", "spectral": "magenta",
        "skip": "grey50", "normal": "white"
    }
    console.print("[bold cyan]🎛 Glitch Slice Visualization (Bars)[/bold cyan]\n")
    for t in transformations:
        orig = t["orig_index"]
        effects = t["effects"] or ["normal"]
        eff = effects[0]
        color = effect_colors.get(eff, "white")
        if "skip" in effects:
            bar = Text(" " * width + " ✖", style="grey50")
        else:
            pos = int(((t["new_index"] or 0) / total_slices) * width)
            bar = Text(" " * pos + "█" * 4, style=color)
        console.print(f"Slice {orig:02d} |", bar, f"| {','.join(effects)}")

def visualize_glitch_map(transformations, total_slices, width=40):
    effect_colors = {
        "reverse": "red", "stutter": "blue", "speed": "orange1",
        "phaser": "green", "distortion": "purple", "ringmod": "yellow",
        "freeze": "cyan", "spectral": "magenta",
        "skip": "grey50", "normal": "white"
    }
    console.print("[bold magenta]🎛 Glitch Slice Visualization (Map)[/bold magenta]\n")
    for t in transformations:
        orig = t["orig_index"]
        effects = t["effects"] or ["normal"]
        eff = effects[0]
        color = effect_colors.get(eff, "white")
        if "skip" in effects:
            line = " " * (width//2) + "✖"
        else:
            start = int((orig / total_slices) * width)
            end = int(((t["new_index"] or 0) / total_slices) * width)
            if start == end:
                line = " " * start + "█"
            elif start < end:
                line = " " * start + "╲" * (end - start) + "█"
            else:
                line = " " * end + "╱" * (start - end) + "█"
        console.print(f"Slice {orig:02d} |", Text(line, style=color), f"| {','.join(effects)}")

# ==== Core Glitch ====
def glitch_section(audio, start, end,
                   slice_ms,
                   glitch_chance,
                   reverse_chance,
                   stutter_chance,
                   skip_chance,
                   speed_chance,
                   speed_range,
                   pan_chance,
                   phaser_chance,
                   distortion_chance,
                   ringmod_chance,
                   freeze_chance,
                   spectral_chance,
                   ringmod_freq,
                   ringmod_var,
                   freeze_repeats,
                   spectral_band,
                   blend="replace"):
    before = audio[:start]
    target = audio[start:end]
    after = audio[end:]

    slices = [target[i:i+slice_ms] for i in range(0, len(target), slice_ms)]
    transformations = []

    if random.random() < glitch_chance:
        random.shuffle(slices)

    glitched = AudioSegment.silent(duration=0)
    for i, chunk in enumerate(slices):
        effects = []
        if random.random() < skip_chance:
            effects.append("skip")
            transformations.append({"orig_index": i, "new_index": None, "effects": effects})
            continue
        if random.random() < reverse_chance:
            chunk = chunk.reverse(); effects.append("reverse")
        if random.random() < stutter_chance:
            chunk = chunk + chunk; effects.append("stutter")
        if random.random() < speed_chance:
            factor = random.uniform(*speed_range)
            chunk = change_speed(chunk, factor); effects.append("speed")
        if random.random() < phaser_chance:
            chunk = apply_phaser(chunk); effects.append("phaser")
        if random.random() < distortion_chance:
            chunk = apply_distortion(chunk, gain=20); effects.append("distortion")
        if random.random() < ringmod_chance:
            freq = ringmod_freq + random.randint(-ringmod_var, ringmod_var)
            chunk = apply_ringmod(chunk, freq=freq); effects.append("ringmod")
        if random.random() < freeze_chance:
            chunk = apply_freeze(chunk, repeats=freeze_repeats); effects.append("freeze")
        if random.random() < spectral_chance:
            chunk = apply_spectral_glitch(chunk, band=spectral_band); effects.append("spectral")

        new_index = len(glitched) // slice_ms
        transformations.append({"orig_index": i, "new_index": new_index, "effects": effects or ["normal"]})
        glitched += chunk

    if blend == "overlay":
        if len(glitched) < len(target):
            glitched = glitched + AudioSegment.silent(duration=(len(target) - len(glitched)))
        elif len(glitched) > len(target):
            glitched = glitched[:len(target)]
        mixed = target.overlay(glitched)
        return before + mixed + after, transformations
    else:
        return before + glitched + after, transformations

def glitch_audio(input_file, output_file,
                 intensity=0.5,
                 section="all",
                 num_bursts=0,
                 burst_length_ms=1000,
                 spread=False,
                 spread_steps=5,
                 spread_growth=1.5,
                 blend="replace",
                 preset=None,
                 visualize="none",
                 ringmod_freq=400,
                 ringmod_var=200,
                 freeze_repeats=10,
                 spectral_band="random",
                 keep_length=True,
                 normalize=False,
                 disables=None):  # ✅ disables dict
    # Auto-detect format
    audio = AudioSegment.from_file(input_file)
    length = len(audio)

    # Presets
    if preset == "matrix":
        intensity = 0.9; spread = True; spread_steps = 6; spread_growth = 1.7; blend = "overlay"
    elif preset == "robotic":
        intensity = 0.7; section = "middle"; blend = "replace"
    elif preset == "subtle":
        intensity = 0.3; num_bursts = 2; burst_length_ms = 800; blend = "overlay"

    # Parameters scaled by intensity (0 if disabled)
    slice_ms       = max(20, int(200 - intensity * 150))
    glitch_chance  = intensity * 0.9
    reverse_chance = 0 if disables["reverse"] else intensity * 0.5
    stutter_chance = 0 if disables["stutter"] else intensity * 0.5
    skip_chance    = 0 if disables["skip"] else intensity * 0.3
    speed_chance   = 0 if disables["speed"] else intensity * 0.6
    speed_range    = (max(0.2, 1.0 - intensity*0.8), 1.0 + intensity*2.0)
    pan_chance     = 0 if disables["pan"] else intensity * 0.4
    phaser_chance  = 0 if disables["phaser"] else intensity * 0.3
    distortion_chance = 0 if disables["distortion"] else intensity * 0.4
    ringmod_chance = 0 if disables["ringmod"] else intensity * 0.3
    freeze_chance  = 0 if disables["freeze"] else intensity * 0.2
    spectral_chance= 0 if disables["spectral"] else intensity * 0.3

    # Section logic
    start, end = 0, length
    if section == "first": start, end = 0, length // 4
    elif section == "middle": start, end = length // 4, 3 * length // 4
    elif section == "last": start, end = 3 * length // 4, length
    elif isinstance(section, tuple): start, end = section

    glitched_audio, transformations = glitch_section(audio, start, end,
                                       slice_ms, glitch_chance, reverse_chance, stutter_chance,
                                       skip_chance, speed_chance, speed_range,
                                       pan_chance, phaser_chance, distortion_chance,
                                       ringmod_chance, freeze_chance, spectral_chance,
                                       ringmod_freq, ringmod_var,
                                       freeze_repeats, spectral_band,
                                       blend)

    # ✅ Keep same length
    if keep_length:
        if len(glitched_audio) < length:
            glitched_audio = glitched_audio + AudioSegment.silent(duration=(length - len(glitched_audio)))
        elif len(glitched_audio) > length:
            glitched_audio = glitched_audio[:length]

    # ✅ Normalize loudness if requested
    if normalize:
        glitched_audio = normalize_to_match(audio, glitched_audio)

    # Export
    out_format = output_file.split(".")[-1]
    glitched_audio.export(output_file, format=out_format)

    if visualize == "bars":
        visualize_glitch_bars(transformations, total_slices=len(transformations))
    elif visualize == "map":
        visualize_glitch_map(transformations, total_slices=len(transformations))

# ==== CLI ====
# ==== CLI ====
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="🎛 Advanced Matrix-style audio glitcher (WAV + MP3, keep-length & normalize)")

    parser.add_argument("input", help="Input audio file path. Format: path/to/file.wav or path/to/file.mp3. Example: input.mp3")
    parser.add_argument("output", help="Output audio file path. Format: path/to/file.wav or path/to/file.mp3. Example: output.wav")

    parser.add_argument("--intensity", type=float, default=0.5,
                        help="Glitch intensity level. Range: 0.0-1.0 (float). Default: 0.5. Examples: 0.3 (subtle), 0.5 (medium), 0.9 (extreme)")
    parser.add_argument("--section", default="all",
                        help="Audio section to glitch. Values: 'all', 'first', 'middle', 'last', or 'start,end' (ms). Default: all. Examples: --section middle, --section 1000,5000")
    parser.add_argument("--num-bursts", type=int, default=0,
                        help="Number of random glitch bursts. Range: 0+ (integer). Default: 0. Example: --num-bursts 3")
    parser.add_argument("--burst-length", type=int, default=1000,
                        help="Average burst length in milliseconds. Range: 1+ (integer). Default: 1000. Example: --burst-length 500")
    parser.add_argument("--spread", action="store_true",
                        help="Enable spreading glitch effect (boolean flag). Default: False. Example: --spread")
    parser.add_argument("--spread-steps", type=int, default=5,
                        help="Number of spread steps. Range: 1+ (integer). Default: 5. Example: --spread-steps 8")
    parser.add_argument("--spread-growth", type=float, default=1.5,
                        help="Spread growth factor. Range: 1.0+ (float). Default: 1.5. Example: --spread-growth 2.0")
    parser.add_argument("--blend", choices=["replace","overlay"], default="replace",
                        help="Blend mode for glitched audio. Values: 'replace' or 'overlay'. Default: replace. Examples: --blend overlay")
    parser.add_argument("--preset", choices=["matrix","robotic","subtle"],
                        help="Preset glitch configurations. Values: 'matrix', 'robotic', 'subtle'. Default: None. Examples: --preset matrix")
    parser.add_argument("--visualize", choices=["none","bars","map"], default="none",
                        help="Visualization mode. Values: 'none', 'bars', 'map'. Default: none. Examples: --visualize bars")

    # Effect params
    parser.add_argument("--ringmod-freq", type=int, default=400,
                        help="Base frequency for ring modulation effect in Hz. Range: 1+ (integer). Default: 400. Example: --ringmod-freq 600")
    parser.add_argument("--ringmod-var", type=int, default=200,
                        help="Frequency variation for ring modulation in Hz. Range: 0+ (integer). Default: 200. Example: --ringmod-var 150")
    parser.add_argument("--freeze-repeats", type=int, default=10,
                        help="Number of repeats for freeze effect. Range: 1+ (integer). Default: 10. Example: --freeze-repeats 15")
    parser.add_argument("--spectral-band", choices=["low","mid","high","random"], default="random",
                        help="Spectral band to glitch. Values: 'low', 'mid', 'high', 'random'. Default: random. Examples: --spectral-band high")

    # Length & loudness management
    parser.add_argument("--no-keep-length", action="store_true",
                        help="Disable keep-length mode (allows output length to differ from input). Default: False (length kept). Example: --no-keep-length")
    parser.add_argument("--normalize", action="store_true",
                        help="Normalize output loudness to match input level (boolean flag). Default: False. Example: --normalize")

    # Disable specific effects
    parser.add_argument("--no-reverse", action="store_true", help="Disable reverse effect entirely")
    parser.add_argument("--no-stutter", action="store_true", help="Disable stutter effect entirely")
    parser.add_argument("--no-skip", action="store_true", help="Disable skip/mute effect entirely")
    parser.add_argument("--no-speed", action="store_true", help="Disable speed warp effect entirely")
    parser.add_argument("--no-pan", action="store_true", help="Disable panning effect entirely")
    parser.add_argument("--no-phaser", action="store_true", help="Disable phaser effect entirely")
    parser.add_argument("--no-distortion", action="store_true", help="Disable distortion effect entirely")
    parser.add_argument("--no-ringmod", action="store_true", help="Disable ring modulation effect entirely")
    parser.add_argument("--no-freeze", action="store_true", help="Disable freeze effect entirely")
    parser.add_argument("--no-spectral", action="store_true", help="Disable spectral glitch effect entirely")

    args = parser.parse_args()

    disables = {
        "reverse": args.no_reverse,
        "stutter": args.no_stutter,
        "skip": args.no_skip,
        "speed": args.no_speed,
        "pan": args.no_pan,
        "phaser": args.no_phaser,
        "distortion": args.no_distortion,
        "ringmod": args.no_ringmod,
        "freeze": args.no_freeze,
        "spectral": args.no_spectral,
    }

    section = args.section
    if "," in str(section):
        try:
            start, end = map(int, section.split(","))
            section = (start, end)
        except:
            section = "all"

    glitch_audio(args.input, args.output,
                 intensity=args.intensity,
                 section=section,
                 num_bursts=args.num_bursts,
                 burst_length_ms=args.burst_length,
                 spread=args.spread,
                 spread_steps=args.spread_steps,
                 spread_growth=args.spread_growth,
                 blend=args.blend,
                 preset=args.preset,
                 visualize=args.visualize,
                 ringmod_freq=args.ringmod_freq,
                 ringmod_var=args.ringmod_var,
                 freeze_repeats=args.freeze_repeats,
                 spectral_band=args.spectral_band,
                 keep_length=not args.no_keep_length,
                 normalize=args.normalize,
                 disables=disables)
 