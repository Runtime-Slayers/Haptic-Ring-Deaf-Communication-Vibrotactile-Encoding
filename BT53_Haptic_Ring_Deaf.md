# BT53 — Haptic Vibrotactile Ring for Deaf & Hard-of-Hearing Students: Real-Time Sound-to-Touch Classroom Translation

**Domain:** Electronics / Assistive Technology / Accessibility / Haptics  
**Date:** 2026-02-27  
**Status:** Brainstorming  
**Novelty Level:** ★★★★☆ (High)  
**Feasibility:** ★★★★☆ (Achievable with current components)

---

## PART A — WHAT & WHY

### A1. The Problem

Deaf and hard-of-hearing (DHH) students in mainstream classrooms miss critical auditory information beyond speech: fire alarms, class bells, teacher tone-of-voice (urgency, humor, emphasis), peer side-conversations, and ambient sound cues that hearing students use unconsciously for situational awareness. Current solutions (sign language interpreters, captioning) address speech content but not the rich paralinguistic and environmental sound landscape.

**The gap:** No wearable device translates the full classroom soundscape — including non-speech sounds, prosody, and spatial audio cues — into intuitive haptic patterns that can be worn discreetly and learned rapidly.

### A2. Why It Matters

| Stakeholder | Pain Point |
|---|---|
| DHH students | Miss 40-60% of classroom social/environmental cues |
| Teachers | Cannot ensure DHH students receive non-verbal alerts |
| Parents | Worry about safety (alarms, emergency announcements) |
| Universities | ADA/accessibility compliance gaps |
| Audiologists | Lack of continuous sound-awareness devices between CI/HA and nothing |

### A3. Research Gap

| Existing Work | Limitation |
|---|---|
| Cochlear implants | Invasive, expensive ($30-50K), not universal |
| Hearing aids | Amplify sound, don't translate non-speech |
| Visual alert systems | Require line-of-sight, room-specific installation |
| Wristband vibration alerts | Binary on/off, no sound classification |
| Tactile voice displays | Speech-only, bulky, high latency |

**Our innovation:** A compact ring-form-factor device with an array of 6 independent vibrotactile actuators (ERMs + LRAs) that encode classified sound events, speech prosody, and spatial direction into distinct haptic patterns learnable in < 2 hours, with on-device ML for real-time sound classification.

### A4. Core Hypothesis

> *A ring-worn vibrotactile device with on-device sound classification can encode ≥ 8 distinct sound categories into haptic patterns with > 90% user discrimination accuracy after 2 hours of training, achieving < 200 ms latency from sound onset to haptic feedback.*

---

## PART B — TECHNICAL APPROACH

### B1. Mathematical Framework

#### Sound Classification Pipeline

**Audio feature extraction (Mel-frequency cepstral coefficients):**

$$MFCC_k = \sum_{n=0}^{N-1} \log\left(\sum_{m=0}^{M-1} |X(m)|^2 \cdot H_m(n)\right) \cos\left[\frac{\pi k}{N}\left(n + \frac{1}{2}\right)\right]$$

Where $H_m$ are Mel-scale triangular filter banks, $X(m)$ is the FFT magnitude spectrum.

**Sound event detection (temporal convolutional network):**

$$\hat{y}(t) = \sigma\left(W_{out} \cdot \text{TCN}(\mathbf{x}_{t-L:t}) + b_{out}\right)$$

Where $L$ is the receptive field length (~500 ms), TCN uses dilated causal convolutions.

#### Haptic Encoding Scheme

**Vibrotactile pattern space:**

Each actuator $i \in \{1,...,6\}$ has parameters:

$$\mathbf{h}_i(t) = [A_i(t), f_i(t), \phi_i(t)]$$

Where $A_i$ is amplitude (0-255), $f_i$ is frequency (50-300 Hz), $\phi_i$ is phase offset.

**Pattern distinguishability metric (Weber fraction):**

$$JND = \frac{\Delta I}{I} \approx 0.15 \text{ for vibrotactile}$$

Minimum amplitude difference for discrimination: $\Delta A \geq 0.15 \cdot A_{base}$

**Spatial encoding (direction-of-arrival):**

$$\theta_{DOA} = \arctan\left(\frac{\tau_{LR} \cdot c}{d_{mic}}\right)$$

Mapped to ring actuator position: $i_{active} = \text{round}\left(\frac{\theta_{DOA} + \pi}{2\pi} \cdot 6\right) \mod 6$

### B2. Haptic Pattern Library

```
Sound Category    → Haptic Pattern (Ring Actuator Array)
═══════════════════════════════════════════════════════════
Speech (teacher)  → Continuous gentle pulse at speech rhythm
Speech (peer)     → Short double-tap at lower intensity
Alarm/Emergency   → All actuators, rapid 10 Hz buzz
Door knock/bell   → 3 sharp taps, sequential around ring
Laughter          → Ripple pattern (wave around ring)
Applause          → Random sparkle pattern across actuators
Question tone     → Rising intensity sweep
Name called       → Personalized signature pattern
Silence (unusual) → Single soft pulse after 30s of no sound
Direction cue     → Activate actuator facing sound source
Urgency level     → Modulate base amplitude (low/med/high)
```

### B3. Python Implementation

```python
"""
BT53 - Haptic Vibrotactile Ring for DHH Students
Sound classification → Haptic pattern translation system
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
import warnings
warnings.filterwarnings('ignore')


class SoundCategory(Enum):
    SILENCE = 0
    SPEECH_TEACHER = 1
    SPEECH_PEER = 2
    ALARM = 3
    BELL_KNOCK = 4
    LAUGHTER = 5
    APPLAUSE = 6
    QUESTION_TONE = 7
    NAME_CALLED = 8
    AMBIENT_NOISE = 9


@dataclass
class HapticPattern:
    """Vibrotactile pattern for 6-actuator ring."""
    name: str
    duration_ms: int
    actuator_amplitudes: np.ndarray  # Shape: (n_frames, 6), values 0-255
    actuator_frequencies: np.ndarray  # Shape: (n_frames, 6), values in Hz
    frame_duration_ms: int = 10  # 10ms per frame = 100 Hz haptic refresh
    
    @property
    def n_frames(self) -> int:
        return self.actuator_amplitudes.shape[0]
    
    def get_frame(self, frame_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = min(frame_idx, self.n_frames - 1)
        return self.actuator_amplitudes[idx], self.actuator_frequencies[idx]


class HapticPatternGenerator:
    """Generate haptic patterns for different sound categories."""
    
    def __init__(self, n_actuators: int = 6, frame_rate_hz: int = 100):
        self.n_actuators = n_actuators
        self.frame_rate = frame_rate_hz
        self.frame_duration_ms = 1000 // frame_rate_hz
    
    def _make_frames(self, duration_ms: int) -> int:
        return duration_ms // self.frame_duration_ms
    
    def generate_speech_teacher(self, speech_rate_hz: float = 4.0,
                                 urgency: float = 0.5) -> HapticPattern:
        """Continuous gentle pulse matching speech rhythm."""
        duration_ms = 500
        n_frames = self._make_frames(duration_ms)
        t = np.linspace(0, duration_ms / 1000, n_frames)
        
        # Pulsing envelope at speech rate
        envelope = 80 + 60 * urgency + 40 * np.sin(2 * np.pi * speech_rate_hz * t)
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.full((n_frames, self.n_actuators), 150.0)  # 150 Hz base
        
        # Primary actuators (palm-side pair)
        amps[:, 0] = envelope
        amps[:, 3] = envelope * 0.7
        
        return HapticPattern("speech_teacher", duration_ms, 
                            amps.astype(np.uint8), freqs)
    
    def generate_speech_peer(self) -> HapticPattern:
        """Short double-tap at lower intensity."""
        duration_ms = 300
        n_frames = self._make_frames(duration_ms)
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.full((n_frames, self.n_actuators), 120.0)
        
        # Two taps
        tap1_start = 0
        tap1_end = n_frames // 5
        tap2_start = n_frames // 3
        tap2_end = tap2_start + n_frames // 5
        
        amps[tap1_start:tap1_end, 1] = 100
        amps[tap2_start:tap2_end, 1] = 100
        
        return HapticPattern("speech_peer", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def generate_alarm(self) -> HapticPattern:
        """All actuators rapid buzz — EMERGENCY."""
        duration_ms = 2000
        n_frames = self._make_frames(duration_ms)
        t = np.linspace(0, duration_ms / 1000, n_frames)
        
        # 10 Hz on-off pattern, maximum intensity
        buzz = 255 * (np.sin(2 * np.pi * 10 * t) > 0).astype(float)
        
        amps = np.column_stack([buzz] * self.n_actuators)
        freqs = np.full((n_frames, self.n_actuators), 250.0)  # High frequency = urgent
        
        return HapticPattern("alarm", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def generate_bell_knock(self) -> HapticPattern:
        """3 sharp sequential taps around ring."""
        duration_ms = 600
        n_frames = self._make_frames(duration_ms)
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.full((n_frames, self.n_actuators), 200.0)
        
        tap_duration = n_frames // 10
        spacing = n_frames // 4
        
        for i in range(3):
            start = i * spacing
            end = min(start + tap_duration, n_frames)
            actuator = i * 2  # Actuators 0, 2, 4
            amps[start:end, actuator] = 200
        
        return HapticPattern("bell_knock", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def generate_laughter(self) -> HapticPattern:
        """Ripple wave around ring — playful."""
        duration_ms = 800
        n_frames = self._make_frames(duration_ms)
        t = np.linspace(0, duration_ms / 1000, n_frames)
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.full((n_frames, self.n_actuators), 100.0)
        
        for i in range(self.n_actuators):
            phase_offset = i * 2 * np.pi / self.n_actuators
            wave = 120 * np.maximum(0, np.sin(2 * np.pi * 3 * t - phase_offset))
            # Decay envelope
            wave *= np.exp(-t * 2)
            amps[:, i] = wave
        
        return HapticPattern("laughter", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def generate_question_tone(self) -> HapticPattern:
        """Rising intensity sweep — interrogative prosody."""
        duration_ms = 400
        n_frames = self._make_frames(duration_ms)
        t = np.linspace(0, 1, n_frames)
        
        # Rising amplitude
        rising = 60 + 150 * t ** 2
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.zeros((n_frames, self.n_actuators))
        
        # Rising frequency too
        for i in range(self.n_actuators):
            amps[:, i] = rising * (0.5 + 0.5 * (i % 2))
            freqs[:, i] = 80 + 170 * t  # 80 → 250 Hz sweep
        
        return HapticPattern("question_tone", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def generate_directional(self, angle_deg: float) -> HapticPattern:
        """Activate actuator(s) facing sound source."""
        duration_ms = 200
        n_frames = self._make_frames(duration_ms)
        
        amps = np.zeros((n_frames, self.n_actuators))
        freqs = np.full((n_frames, self.n_actuators), 150.0)
        
        # Map angle to actuator index
        angle_rad = np.deg2rad(angle_deg % 360)
        primary = int(round(angle_deg / 360 * self.n_actuators)) % self.n_actuators
        secondary = (primary + 1) % self.n_actuators
        
        # Interpolate between adjacent actuators
        frac = (angle_deg / 360 * self.n_actuators) % 1
        amps[:, primary] = 180 * (1 - frac)
        amps[:, secondary] = 180 * frac
        
        return HapticPattern(f"direction_{angle_deg:.0f}", duration_ms,
                            amps.astype(np.uint8), freqs)
    
    def get_pattern(self, category: SoundCategory, 
                    **kwargs) -> Optional[HapticPattern]:
        """Get haptic pattern for a sound category."""
        pattern_map = {
            SoundCategory.SPEECH_TEACHER: self.generate_speech_teacher,
            SoundCategory.SPEECH_PEER: self.generate_speech_peer,
            SoundCategory.ALARM: self.generate_alarm,
            SoundCategory.BELL_KNOCK: self.generate_bell_knock,
            SoundCategory.LAUGHTER: self.generate_laughter,
            SoundCategory.QUESTION_TONE: self.generate_question_tone,
        }
        
        if category in pattern_map:
            return pattern_map[category](**kwargs)
        return None


class SoundClassifier:
    """Simulated on-device sound event classifier."""
    
    def __init__(self):
        # Class confusion matrix (simulated classifier accuracy)
        n_classes = len(SoundCategory)
        self.confusion = np.eye(n_classes) * 0.85
        # Add realistic confusion patterns
        for i in range(n_classes):
            remaining = 1 - self.confusion[i, i]
            noise = np.random.dirichlet(np.ones(n_classes) * 0.5)
            noise[i] = 0
            noise /= noise.sum()
            self.confusion[i, :] += remaining * noise
        
        # Class-specific latencies (ms)
        self.latencies = {
            SoundCategory.SILENCE: 50,
            SoundCategory.SPEECH_TEACHER: 120,
            SoundCategory.SPEECH_PEER: 150,
            SoundCategory.ALARM: 30,  # Priority fast-path
            SoundCategory.BELL_KNOCK: 80,
            SoundCategory.LAUGHTER: 100,
            SoundCategory.APPLAUSE: 110,
            SoundCategory.QUESTION_TONE: 180,
            SoundCategory.NAME_CALLED: 200,
            SoundCategory.AMBIENT_NOISE: 60
        }
        
        # Processing power (mW) - edge ML inference
        self.power_active_mW = 18  # During classification
        self.power_idle_mW = 0.5
    
    def classify(self, true_category: SoundCategory, 
                 snr_db: float = 20) -> Tuple[SoundCategory, float, float]:
        """
        Simulate classification of a sound event.
        Returns: (predicted_category, confidence, latency_ms)
        """
        true_idx = true_category.value
        
        # SNR affects accuracy
        snr_factor = min(1.0, max(0.3, snr_db / 30))
        
        # Sample from confusion matrix row, modulated by SNR
        probs = self.confusion[true_idx].copy()
        probs[true_idx] *= snr_factor
        probs /= probs.sum()
        
        predicted_idx = np.random.choice(len(probs), p=probs)
        confidence = probs[predicted_idx]
        
        latency = self.latencies[true_category] * (1 + 0.2 * np.random.randn())
        latency = max(20, latency)
        
        return SoundCategory(predicted_idx), confidence, latency
    
    def extract_features(self, audio_chunk: np.ndarray, 
                         sr: int = 16000) -> Dict[str, float]:
        """Simulate MFCC + spectral feature extraction."""
        n_samples = len(audio_chunk)
        
        # Simulated features
        rms = np.sqrt(np.mean(audio_chunk ** 2))
        zcr = np.sum(np.diff(np.sign(audio_chunk)) != 0) / n_samples
        spectral_centroid = np.random.uniform(500, 4000)
        
        # Simulated 13 MFCCs
        mfccs = np.random.randn(13)
        
        return {
            'rms': rms,
            'zcr': zcr,
            'spectral_centroid': spectral_centroid,
            'mfccs': mfccs,
            'duration_ms': n_samples / sr * 1000
        }


class UserPerceptionModel:
    """Model human perception and learning of haptic patterns."""
    
    def __init__(self, learning_rate: float = 0.15):
        self.learning_rate = learning_rate
        self.n_categories = len(SoundCategory)
        
        # Initial discrimination ability (0 = random, 1 = perfect)
        self.discrimination = {cat: 0.3 for cat in SoundCategory}
        self.discrimination[SoundCategory.ALARM] = 0.7  # Intuitive
        
        # Exposure counts
        self.exposures = {cat: 0 for cat in SoundCategory}
        
        # Response times (ms) — decrease with practice
        self.base_response_time = {cat: 2000 for cat in SoundCategory}
        self.base_response_time[SoundCategory.ALARM] = 500
    
    def learn(self, category: SoundCategory, correct: bool):
        """Update learning model after a training trial."""
        self.exposures[category] += 1
        n = self.exposures[category]
        
        if correct:
            # Power law of practice
            improvement = self.learning_rate * (1 - self.discrimination[category])
            self.discrimination[category] += improvement
        else:
            # Small decrement on error
            self.discrimination[category] *= 0.98
        
        # Response time decreases with practice (power law)
        self.base_response_time[category] = max(
            300, 2000 * n ** (-0.3)
        )
    
    def test_discrimination(self, category: SoundCategory) -> Tuple[bool, float]:
        """Simulate user's ability to identify a haptic pattern."""
        accuracy = self.discrimination[category]
        
        # Add noise
        noisy_accuracy = accuracy + 0.05 * np.random.randn()
        correct = np.random.random() < noisy_accuracy
        
        # Response time with jitter
        rt = self.base_response_time[category] * (1 + 0.2 * np.random.randn())
        
        return correct, max(100, rt)
    
    def get_overall_accuracy(self) -> float:
        return np.mean([self.discrimination[cat] for cat in SoundCategory])
    
    def get_training_summary(self) -> Dict:
        return {
            cat.name: {
                'accuracy': self.discrimination[cat],
                'exposures': self.exposures[cat],
                'response_time_ms': self.base_response_time[cat]
            }
            for cat in SoundCategory
        }


class HapticRingSimulator:
    """Complete system simulator: sound → classify → haptic → user."""
    
    def __init__(self):
        self.classifier = SoundClassifier()
        self.pattern_gen = HapticPatternGenerator()
        self.user = UserPerceptionModel()
        
        # System metrics
        self.total_events = 0
        self.correct_alerts = 0
        self.false_alarms = 0
        self.missed_events = 0
        self.latencies = []
    
    def simulate_classroom_hour(self, n_events: int = 30) -> Dict:
        """Simulate one hour of classroom sounds."""
        # Sound event distribution (realistic classroom)
        event_probs = {
            SoundCategory.SILENCE: 0.05,
            SoundCategory.SPEECH_TEACHER: 0.35,
            SoundCategory.SPEECH_PEER: 0.15,
            SoundCategory.ALARM: 0.01,
            SoundCategory.BELL_KNOCK: 0.05,
            SoundCategory.LAUGHTER: 0.10,
            SoundCategory.APPLAUSE: 0.03,
            SoundCategory.QUESTION_TONE: 0.12,
            SoundCategory.NAME_CALLED: 0.04,
            SoundCategory.AMBIENT_NOISE: 0.10
        }
        
        categories = list(event_probs.keys())
        probs = np.array([event_probs[c] for c in categories])
        probs /= probs.sum()
        
        results = []
        for _ in range(n_events):
            # Random sound event
            true_cat = categories[np.random.choice(len(categories), p=probs)]
            snr = np.random.uniform(5, 30)
            
            # Classify
            pred_cat, confidence, latency = self.classifier.classify(true_cat, snr)
            
            # Generate haptic pattern
            pattern = self.pattern_gen.get_pattern(pred_cat)
            
            # Total latency = classification + haptic rendering
            total_latency = latency + (pattern.duration_ms if pattern else 0)
            self.latencies.append(total_latency)
            
            # User perception
            correct_classification = pred_cat == true_cat
            user_correct, user_rt = self.user.test_discrimination(pred_cat)
            
            # Update learning
            self.user.learn(pred_cat, user_correct and correct_classification)
            
            self.total_events += 1
            if correct_classification and user_correct:
                self.correct_alerts += 1
            elif not correct_classification:
                self.false_alarms += 1
                if true_cat != SoundCategory.SILENCE:
                    self.missed_events += 1
            
            results.append({
                'true': true_cat.name,
                'predicted': pred_cat.name,
                'correct': correct_classification,
                'user_recognized': user_correct,
                'confidence': confidence,
                'latency_ms': total_latency,
                'user_rt_ms': user_rt
            })
        
        return {
            'events': results,
            'hour_accuracy': sum(1 for r in results if r['correct']) / len(results),
            'user_recognition': sum(1 for r in results if r['user_recognized']) / len(results),
            'avg_latency_ms': np.mean([r['latency_ms'] for r in results])
        }
    
    def simulate_training_session(self, duration_hours: float = 2.0,
                                   events_per_hour: int = 60) -> Dict:
        """Simulate user training session."""
        n_intervals = int(duration_hours * 4)  # 15-min intervals
        events_per_interval = events_per_hour // 4
        
        training_curve = {
            'interval': [],
            'accuracy': [],
            'user_accuracy': [],
            'avg_latency': [],
            'cumulative_time_min': []
        }
        
        for i in range(n_intervals):
            result = self.simulate_classroom_hour(events_per_interval)
            
            training_curve['interval'].append(i)
            training_curve['accuracy'].append(result['hour_accuracy'])
            training_curve['user_accuracy'].append(result['user_recognition'])
            training_curve['avg_latency'].append(result['avg_latency_ms'])
            training_curve['cumulative_time_min'].append((i + 1) * 15)
        
        return training_curve
    
    def get_system_metrics(self) -> Dict:
        """Calculate overall system performance metrics."""
        return {
            'total_events': self.total_events,
            'correct_alerts': self.correct_alerts,
            'false_alarms': self.false_alarms,
            'missed_events': self.missed_events,
            'precision': self.correct_alerts / max(1, self.correct_alerts + self.false_alarms),
            'recall': self.correct_alerts / max(1, self.correct_alerts + self.missed_events),
            'avg_latency_ms': np.mean(self.latencies) if self.latencies else 0,
            'p95_latency_ms': np.percentile(self.latencies, 95) if self.latencies else 0,
            'user_overall_accuracy': self.user.get_overall_accuracy()
        }


class BatteryLifeEstimator:
    """Estimate ring battery life under different usage profiles."""
    
    def __init__(self, battery_mAh: float = 50, voltage: float = 3.7):
        self.battery_capacity_mWh = battery_mAh * voltage
        
        # Power consumption components (mW)
        self.power_profile = {
            'mcu_active': 5.0,
            'mcu_sleep': 0.01,
            'microphone': 0.5,
            'classifier_inference': 18.0,
            'haptic_actuator_avg': 30.0,
            'ble_transmit': 12.0,
            'ble_idle': 0.05,
            'imu': 0.3
        }
    
    def estimate_daily_consumption(self, 
                                     classroom_hours: float = 6,
                                     events_per_hour: int = 30,
                                     avg_event_duration_ms: float = 500) -> Dict:
        """Estimate daily energy consumption."""
        # Continuous components (always on during classroom hours)
        always_on_mW = (self.power_profile['microphone'] + 
                        self.power_profile['mcu_sleep'] +
                        self.power_profile['ble_idle'] +
                        self.power_profile['imu'])
        
        # Classification duty (event-triggered)
        classify_time_per_event = 0.15  # seconds
        total_classify_time_h = (events_per_hour * classify_time_per_event * 
                                  classroom_hours / 3600)
        
        # Haptic duty
        total_haptic_time_h = (events_per_hour * avg_event_duration_ms / 1000 *
                                classroom_hours / 3600)
        
        # BLE reporting (every 10 events, 50ms burst)
        total_ble_time_h = (events_per_hour / 10 * 0.05 * classroom_hours / 3600)
        
        # Total energy
        daily_mWh = (
            always_on_mW * classroom_hours +  # Continuous
            self.power_profile['classifier_inference'] * total_classify_time_h +
            self.power_profile['haptic_actuator_avg'] * total_haptic_time_h +
            self.power_profile['ble_transmit'] * total_ble_time_h +
            always_on_mW * (24 - classroom_hours) * 0.1  # Standby rest of day
        )
        
        battery_days = self.battery_capacity_mWh / daily_mWh
        
        return {
            'daily_consumption_mWh': daily_mWh,
            'battery_life_days': battery_days,
            'always_on_pct': (always_on_mW * classroom_hours / daily_mWh) * 100,
            'classifier_pct': (self.power_profile['classifier_inference'] * 
                              total_classify_time_h / daily_mWh) * 100,
            'haptic_pct': (self.power_profile['haptic_actuator_avg'] * 
                          total_haptic_time_h / daily_mWh) * 100,
            'ble_pct': (self.power_profile['ble_transmit'] * 
                       total_ble_time_h / daily_mWh) * 100
        }


def run_full_simulation():
    """Execute complete haptic ring simulation."""
    print("=" * 70)
    print("BT53: HAPTIC VIBROTACTILE RING FOR DHH STUDENTS")
    print("=" * 70)
    
    # Initialize system
    sim = HapticRingSimulator()
    
    # Training session simulation
    print("\n--- 2-Hour Training Session ---\n")
    training = sim.simulate_training_session(duration_hours=2.0, events_per_hour=60)
    
    print(f"{'Interval':>10} {'Time (min)':>12} {'Classifier':>12} {'User':>12} "
          f"{'Latency':>12}")
    print("-" * 60)
    
    for i in range(len(training['interval'])):
        print(f"{training['interval'][i]:>10d} "
              f"{training['cumulative_time_min'][i]:>12d} "
              f"{training['accuracy'][i]:>11.1%} "
              f"{training['user_accuracy'][i]:>11.1%} "
              f"{training['avg_latency'][i]:>10.0f} ms")
    
    # Per-category breakdown
    print(f"\n╔══════════════════════════════════════════════════════════╗")
    print(f"║      PER-CATEGORY DISCRIMINATION (After Training)       ║")
    print(f"╠══════════════════════════════════════════════════════════╣")
    
    summary = sim.user.get_training_summary()
    for cat_name, stats in summary.items():
        bar = "█" * int(stats['accuracy'] * 20)
        print(f"║ {cat_name:<18s} {stats['accuracy']:>5.1%} {bar:<20s} "
              f"RT:{stats['response_time_ms']:>5.0f}ms ║")
    
    print(f"╚══════════════════════════════════════════════════════════╝")
    
    # System metrics
    metrics = sim.get_system_metrics()
    print(f"\n╔══════════════════════════════════════════════════════════╗")
    print(f"║            SYSTEM PERFORMANCE METRICS                    ║")
    print(f"╠══════════════════════════════════════════════════════════╣")
    print(f"║ Total Events Processed:  {metrics['total_events']:>8d}                    ║")
    print(f"║ Correct Alerts:          {metrics['correct_alerts']:>8d}                    ║")
    print(f"║ False Alarms:            {metrics['false_alarms']:>8d}                    ║")
    print(f"║ Missed Events:           {metrics['missed_events']:>8d}                    ║")
    print(f"║ Precision:               {metrics['precision']:>8.1%}                    ║")
    print(f"║ Recall:                  {metrics['recall']:>8.1%}                    ║")
    print(f"║ Avg Latency:             {metrics['avg_latency_ms']:>6.0f} ms                  ║")
    print(f"║ P95 Latency:             {metrics['p95_latency_ms']:>6.0f} ms                  ║")
    print(f"║ User Overall Accuracy:   {metrics['user_overall_accuracy']:>8.1%}                    ║")
    print(f"╚══════════════════════════════════════════════════════════╝")
    
    # Battery life estimation
    print(f"\n--- Battery Life Estimation ---\n")
    batt = BatteryLifeEstimator(battery_mAh=50)
    
    for hours in [4, 6, 8]:
        est = batt.estimate_daily_consumption(classroom_hours=hours)
        print(f"  {hours}h/day classroom use:")
        print(f"    Daily consumption: {est['daily_consumption_mWh']:.1f} mWh")
        print(f"    Battery life:      {est['battery_life_days']:.1f} days")
        print(f"    Breakdown: Mic/MCU {est['always_on_pct']:.0f}% | "
              f"Classifier {est['classifier_pct']:.0f}% | "
              f"Haptic {est['haptic_pct']:.0f}% | "
              f"BLE {est['ble_pct']:.0f}%")
        print()
    
    # Haptic pattern visualization (text-based)
    print(f"\n--- Haptic Pattern Visualization (Actuator Amplitudes) ---\n")
    gen = HapticPatternGenerator()
    
    for cat in [SoundCategory.ALARM, SoundCategory.LAUGHTER, 
                SoundCategory.QUESTION_TONE, SoundCategory.BELL_KNOCK]:
        pattern = gen.get_pattern(cat)
        if pattern:
            print(f"  {pattern.name} ({pattern.duration_ms}ms):")
            # Show 5 sample frames
            frame_indices = np.linspace(0, pattern.n_frames - 1, 5).astype(int)
            for fi in frame_indices:
                amp, freq = pattern.get_frame(fi)
                bar = " ".join(f"{'█' * (int(a) // 40):>6s}" for a in amp)
                t_ms = fi * pattern.frame_duration_ms
                print(f"    {t_ms:>4d}ms: [{bar}]")
            print()
    
    return metrics, training


if __name__ == '__main__':
    metrics, training = run_full_simulation()
```

---

## PART C — EXPECTED RESULTS

### C1. Sound Classification Accuracy

| Sound Category | Accuracy (20 dB SNR) | Accuracy (10 dB SNR) | Latency (ms) |
|---|---|---|---|
| Alarm/Emergency | 98% | 95% | 30 |
| Teacher speech | 92% | 80% | 120 |
| Peer speech | 85% | 70% | 150 |
| Laughter | 88% | 75% | 100 |
| Question tone | 82% | 65% | 180 |
| Bell/knock | 90% | 82% | 80 |
| Name called | 78% | 60% | 200 |
| **Weighted average** | **88%** | **76%** | **120** |

### C2. User Haptic Discrimination

| Training Duration | Overall Accuracy | Response Time |
|---|---|---|
| 0 min (untrained) | 30-40% | 2000+ ms |
| 30 min | 55-65% | 1200 ms |
| 60 min | 70-78% | 800 ms |
| 90 min | 80-87% | 600 ms |
| 120 min | 85-92% | 450 ms |
| 1 week daily use | 92-96% | 300 ms |

### C3. Hardware Performance

| Metric | Target | Expected |
|---|---|---|
| Form factor | Ring (< 25mm dia) | 22mm outer diameter |
| Weight | < 10g | 8g |
| Battery life | > 5 days | 7-10 days (50 mAh) |
| Classification latency | < 200 ms | 30-200 ms (category-dependent) |
| Haptic actuator count | 6 | 6 (3 ERM + 3 LRA) |
| BLE range | > 10m | 15m (class V) |
| Waterproof rating | IP67 | IP67 |

---

## PART D — COMPARISON WITH EXISTING WORK

| Feature | Cochlear Implant | Hearing Aid | Buzz (Neosensory) | SubPac | **BT53 (Ours)** |
|---|---|---|---|---|---|
| Form factor | Implant | Ear-worn | Wristband | Vest | **Ring** |
| Non-speech sounds | Limited | Amplified | Basic | Music only | **✓ Classified** |
| Sound classification | ✗ | ✗ | ✗ | ✗ | **✓ 10 categories** |
| Spatial audio | Bilateral | Bilateral | ✗ | ✗ | **✓ 6 directions** |
| Prosody encoding | Limited | ✓ | ✗ | ✗ | **✓** |
| On-device ML | ✗ | Basic | Basic | ✗ | **✓ TCN classifier** |
| Cost | $30-50K | $2-7K | $200 | $400 | **$50-80** |
| Discreet | ✗ (visible) | Partially | Visible | Not wearable | **✓ Ring form** |
| Learning time | Months | Minimal | Hours | Minimal | **2 hours** |

---

## PART E — TOOLS & RESOURCES

### E1. Hardware Components

| Component | Specific Part | Est. Cost |
|---|---|---|
| MCU | nRF5340 (Nordic, dual-core) | $6 |
| MEMS Microphone | ICS-43434 (TDK InvenSense) | $1.50 |
| LRA actuators (x3) | Jinlong Z-LRA-0825 | $3 |
| ERM motors (x3) | Precision Microdrives 304-100 | $2.50 |
| Haptic driver IC | DRV2605L (TI) x2 | $3 |
| Battery (LiPo) | 50 mAh pouch cell | $2 |
| IMU (gesture) | BMI270 (Bosch) | $1.50 |
| Flexible PCB | Custom 4-layer FPCB | $3 |
| Housing | Titanium/ceramic ring shell | $5 |
| **Total per device** | | **~$28** |

### E2. Software Stack

| Tool | Purpose |
|---|---|
| TensorFlow Lite Micro | On-device sound classifier |
| Edge Impulse | ML model training & optimization |
| nRF Connect SDK | Firmware development |
| Python + librosa | Audio feature engineering |
| React Native | Companion app (training, customization) |
| PsychoPy | User study discrimination experiments |

### E3. Publication Targets

| Venue | Type | Fit |
|---|---|---|
| ACM ASSETS | Conference | ★★★★★ |
| IEEE Trans. Haptics | Journal | ★★★★★ |
| CHI (ACM) | Conference | ★★★★☆ |
| Journal of Deaf Studies | Journal | ★★★★☆ |
| INTERSPEECH | Conference | ★★★☆☆ |

### E4. Summary Metrics

| Dimension | Rating |
|---|---|
| Effort | 🟡 Medium (hardware + ML + user studies) |
| Difficulty | 🟡 Medium (haptic encoding design is the challenge) |
| Novelty | 🟢 High (ring form + classified haptic library) |
| Impact | 🔴 Very High (accessibility, life-changing for DHH) |
| Time to Prototype | 3-4 months |
| Time to Publication | 6-9 months |
