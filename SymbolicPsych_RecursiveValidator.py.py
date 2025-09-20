#SymbolicPsych_RecursiveValidator.py (v2.0)

#This script simulates symbolic psychology dynamics for agents, modeling psychological constructs like identity strength, coherence, trauma repair, and symbolic entropy. It uses a symbolic framework with updated SFT v5.0/ERF v4.3/FCWF v3.0/Hyperverse v8.0 integration to study how agents respond to trauma, therapy, and symbolic stimuli across different experimental groups (e.g., control, trauma, therapy, symbolic_exposure). The simulation generates detailed metrics and visualizations to validate empirical mappings to psychological instruments.

#2.0 Updates:
#- Integrated ERF v4.3 for continuum transcendence gating with uncertainty $\sigma$.
#- Added FCWF v3.0 motif bridges for narrative coherence $W_{\text{eff}}$ weaving.
#- Incorporated Symbolic Gravity v3.1 leak index $L$ and adversarial thinning $\epsilon_{\text{adv}}$ with quarantine.
#- Added Hyperverse v8.0 narrative branes for worldvolume geometry (simplified as shear $\Sigma$ in belief friction).
#- New KPIs: Recovery half-life, $\Delta W / \text{tick}$.
#- Bounded time dilation $\Delta t'$ under high drift.
#- Swarm consensus $\Pi$ for gating.
#- Multi-substrate shifts (e.g., 'neural' to 'quantum' for transcendence).

import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import uuid
import json
from zlib import compress
from transformers import BertTokenizer, BertModel  # For motif bridges
import torch
from sklearn.cluster import KMeans  # For motif centroids
from scipy.spatial.distance import cosine

# Configuration class for simulation parameters (updated for v2.0)
class SimConfig:
    """Simulation configuration parameters."""
    OUTPUT_DIR = "symbolic_psych_v2_output"
    STEPS = 200
    IDENTITY_DRIFT_STD = 0.02
    TRAUMA_IMPACT_SCALE = 0.01
    INTERVENTION_SCALE = 0.01
    STIMULUS_SCALE = 0.005
    TRAUMA_DEFLECTION_PROB = 0.1
    TRAUMA_DEFLECTION_MEAN = 0.1
    TRAUMA_DEFLECTION_STD = 0.05
    CURVATURE_DRIFT_STD = 0.01
    MEMORY_COHERENCE_DECAY = 0.005
    MEMORY_COHERENCE_GAIN = 0.01
    BELIEF_FRICTION_INCREASE = 0.01
    BELIEF_FRICTION_DECREASE = 0.01
    RANDOM_SEED = 42
    COLLAPSE_THRESHOLD = 0.2
    REPAIR_STRENGTH = 0.1  # Increased from 0.05 to aid recovery
    CLI_WEIGHT_COHERENCE = 0.4
    ALPHA_SFT = 80.0
    EPSILON_SFT = 1e-43
    GAMMA_SFT = 0.21
    ETHICS_THRESHOLD = 0.2
    INFLUENCE_THRESHOLD = 0.8
    INFLUENCE_STRENGTH = 0.05
    # New v2.0 params
    THETA_W = 0.60  # Narrative coherence threshold
    L_C = 0.20  # Leak index quarantine threshold
    T_SIGMA = 0.05  # Uncertainty threshold for gating
    EPS_ADV_PROB = 0.05  # Probability of adversarial spike
    EPS_ADV_MAX = 0.25  # Max adversarial thinning
    BERT_DIM = 768  # For motif embeddings
    MOTIF_LR = 0.01  # Gradient descent lr for bridges
    COSINE_CAP = 0.9  # Cap for cosine similarity stability
    T_GAMMA = 0.62  # Drift threshold for time dilation
    T_CONSENT = 0.98  # Swarm consensus threshold for transcendence
    RECOVERY_HALF_LIFE_TARGET = 25  # KPI benchmark (ticks)

# Create the new output folder if it doesn't exist
try:
    os.makedirs(SimConfig.OUTPUT_DIR, exist_ok=True)
except OSError as e:
    print(f"Error creating output directory {SimConfig.OUTPUT_DIR}: {e}")

# Expanded symbolic corpus with new archetypes
SYMBOLIC_CORPUS = {
    "trauma": ["loss", "fear", "disruption", "grief", "chaos"],
    "resilience": ["hope", "strength", "connection", "growth", "clarity"],
    "vision": ["insight", "prophecy", "destiny", "intuition", "foresight"],
    "abandonment": ["loneliness", "neglect", "isolation", "yearning", "emptiness"],
    "innovation": ["creation", "logic", "structure", "precision", "invention"]
}

# Abstract base class for stimulus plugins
class StimulusPlugin:
    """Abstract base class for custom stimulus plugins."""
    def apply(self, agent, t):
        pass

class DefaultStimulusPlugin(StimulusPlugin):
    """Default stimulus plugin applying random stimulus."""
    def apply(self, agent, t):
        return np.random.normal(0, 0.1)

class SemanticStimulusPlugin(StimulusPlugin):
    """Stimulus plugin using symbolic corpus modulated by agent tags."""
    def apply(self, agent, t):
        """Apply semantic stimulus based on agent tag and corpus."""
        tag_map = {
            "war survivor": ("trauma", -0.15),
            "philosopher": ("resilience", 0.1),
            "dreamer": (np.random.choice(["trauma", "resilience"]), np.random.normal(0, 0.05)),
            "seer": ("vision", 0.12),
            "orphan": ("abandonment", -0.1),
            "engineer": ("innovation", 0.08)
        }
        corpus_key, stimulus_base = tag_map.get(agent.tag, ("resilience", 0.05))
        if isinstance(corpus_key, np.str_):
            symbol = np.random.choice(SYMBOLIC_CORPUS[corpus_key])
        else:
            symbol = np.random.choice(SYMBOLIC_CORPUS[corpus_key])
        return stimulus_base + np.random.normal(0, 0.02)  # Slight variation

# Load BERT for motif bridges (v2.0 addition)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def get_bert_embedding(text):
    """Get BERT embedding for a text symbol (v2.0)."""
    inputs = tokenizer(text, return_tensors="pt")
    outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

class SymbolicAgent:
    """Symbolic Agent class with psychological metrics (updated for v2.0)."""
    def __init__(self, identity_strength=1.0, therapy_effectiveness=0.5, seed=None, tag="default", group="control", trauma_index=0.0):
        np.random.seed(seed)
        self.id = str(uuid.uuid4())[:8]
        self.tag = tag
        self.group = group
        self.identity_strength = identity_strength
        self.coherence = 1.0
        self.curvature = 0.0
        self.memory_coherence = 1.0
        self.belief_friction = 0.0
        self.symbolic_recursion = 1.0
        self.trauma_repair = 0.0
        self.neuro_symbolic_alignment = 1.0
        self.intervention_effectiveness = therapy_effectiveness
        self.symbolic_stimulus = 0.0
        self.trauma_index = trauma_index
        self.psi_eff = 1.0
        self.gamma_eff = 0.0
        self.omega_eff = 1.0
        self.symbolic_entropy_delta = 0.0
        self.collapse_likelihood_index = 0.0
        self.narrative_complexity = 1.0
        self.sft_tensor = 0.0  # Initialize to avoid attribute error
        self.neighbors = []  # For agent influence network
        self.stimulus_plugin = SemanticStimulusPlugin()  # Default to semantic
        # v2.0 new attributes
        self.leak_index = 0.0  # L
        self.uncertainty = 0.05  # σ (initial low)
        self.narrative_coherence_eff = 1.0  # W_eff
        self.adversarial_thinning = 0.0  # ε_adv
        self.consensus_pi = 1.0  # Π (initial full agreement)
        self.substrate = 'neural'  # Starting substrate (can transcend to 'quantum')
        self.motifs = [get_bert_embedding(symbol) for symbol in SYMBOLIC_CORPUS['resilience']]  # Initial motifs
        self.recovery_half_life = 0  # KPI tracker (reset on collapse)

    def compute_base_metrics(self, t):
        """Compute base metrics without influence (v2.0 split)."""
        # Base updates (from v1.0)
        self.identity_strength += np.random.normal(0, SimConfig.IDENTITY_DRIFT_STD)
        self.identity_strength = np.clip(self.identity_strength, 0, 1)
        self.curvature += np.random.normal(0, SimConfig.CURVATURE_DRIFT_STD)
        self.curvature = np.clip(self.curvature, 0, 1)
        self.memory_coherence -= SimConfig.MEMORY_COHERENCE_DECAY
        self.memory_coherence = np.clip(self.memory_coherence, 0, 1)
        self.belief_friction += SimConfig.BELIEF_FRICTION_INCREASE if np.random.rand() < 0.1 else -SimConfig.BELIEF_FRICTION_DECREASE
        self.belief_friction = np.clip(self.belief_friction, 0, 1)
        self.symbolic_recursion = (self.memory_coherence + self.coherence) / 2
        self.trauma_repair = self.intervention_effectiveness * (1 - self.trauma_index)
        self.neuro_symbolic_alignment = (self.memory_coherence + self.symbolic_recursion) / 2
        self.psi_eff = np.exp(-self.gamma_eff) / (1 + np.exp(-self.gamma_eff))
        self.omega_eff = 1 - self.curvature
        self.symbolic_entropy_delta = self.gamma_eff - self.psi_eff
        self.collapse_likelihood_index = SimConfig.CLI_WEIGHT_COHERENCE * (1 - self.coherence) + (1 - SimConfig.CLI_WEIGHT_COHERENCE) * self.curvature
        self.narrative_complexity = self.symbolic_recursion * (1 - self.belief_friction)

        # Apply stimulus
        stimulus = self.stimulus_plugin.apply(self, t)
        self.symbolic_stimulus += stimulus
        self.symbolic_stimulus = np.clip(self.symbolic_stimulus, -1, 1)

        # Trauma deflection (with reduced impact)
        if np.random.rand() < SimConfig.TRAUMA_DEFLECTION_PROB:
            trauma_deflection = np.random.normal(SimConfig.TRAUMA_DEFLECTION_MEAN, SimConfig.TRAUMA_DEFLECTION_STD)
            self.identity_strength -= trauma_deflection * SimConfig.TRAUMA_IMPACT_SCALE * self.trauma_index
            self.coherence -= trauma_deflection * SimConfig.TRAUMA_IMPACT_SCALE * self.trauma_index
            self.memory_coherence -= trauma_deflection * SimConfig.TRAUMA_IMPACT_SCALE * self.trauma_index

        # Intervention effects
        if self.intervention_effectiveness > 0:
            intervention_effect = self.intervention_effectiveness * SimConfig.INTERVENTION_SCALE
            self.identity_strength += intervention_effect
            self.coherence += intervention_effect
            self.memory_coherence += SimConfig.MEMORY_COHERENCE_GAIN
            self.curvature -= intervention_effect
            self.belief_friction -= intervention_effect
            self.gamma_eff -= intervention_effect
            self.trauma_index -= intervention_effect * 0.5  # Gradual trauma reduction

        # Clamp values
        self.identity_strength = np.clip(self.identity_strength, 0, 1)
        self.coherence = np.clip(self.coherence, 0, 1)
        self.memory_coherence = np.clip(self.memory_coherence, 0, 1)
        self.curvature = np.clip(self.curvature, 0, 1)
        self.belief_friction = np.clip(self.belief_friction, 0, 1)
        self.gamma_eff = np.clip(self.gamma_eff, 0, 1)
        self.trauma_index = np.clip(self.trauma_index, 0, 1)

        # SFT tensor integration
        self.sft_tensor = SimConfig.ALPHA_SFT * self.psi_eff + SimConfig.EPSILON_SFT * self.gamma_eff**2 - SimConfig.GAMMA_SFT * self.omega_eff

        # v2.0 updates (pre-influence)
        # Leak index update
        self.leak_index += np.random.normal(0, 0.01)  # Drift
        self.leak_index = np.clip(self.leak_index, 0, 1)
        
        # Uncertainty update
        self.uncertainty = np.random.normal(0.05, 0.01)  # Varies per step
        self.uncertainty = np.clip(self.uncertainty, 0, 0.2)
        
        # Adversarial thinning (random spike)
        if np.random.rand() < SimConfig.EPS_ADV_PROB:
            self.adversarial_thinning += np.random.uniform(0.05, SimConfig.EPS_ADV_MAX)
        self.adversarial_thinning = np.clip(self.adversarial_thinning, 0, SimConfig.EPS_ADV_MAX)
        
        # Narrative coherence (W_eff) via motif bridges
        if len(self.motifs) > 1:
            embeddings = np.array(self.motifs).squeeze(1)  # Squeeze to 2D [num_motifs, 768]
            kmeans = KMeans(n_clusters=1, n_init=10)
            kmeans.fit(embeddings)
            centroid = kmeans.cluster_centers_[0]
            similarities = [1 - cosine(emb, centroid) for emb in embeddings]
            w = np.mean(similarities)
            w = np.clip(w, 0, SimConfig.COSINE_CAP)  # Cap for stability
            self.narrative_coherence_eff = w * (1 - self.adversarial_thinning)
        else:
            self.narrative_coherence_eff = 1.0
        
        # Swarm consensus (Π) for gating (simplified as avg neighbor agreement)
        if self.neighbors:
            agreements = [np.abs(self.psi_eff - a.psi_eff) < 0.1 for a in agents if a.id in self.neighbors]
            self.consensus_pi = np.mean(agreements) if agreements else 1.0
        else:
            self.consensus_pi = 1.0
        
        # Collapse predicate check (v2.0)
        collapse = (self.psi_eff < SimConfig.COLLAPSE_THRESHOLD) or \
                   (self.gamma_eff > SimConfig.T_GAMMA and self.omega_eff < 0.5) or \
                   (self.leak_index > SimConfig.L_C)
        if collapse:
            self.recovery_half_life = t  # Start tracking on collapse (KPI)
        if collapse and self.uncertainty < SimConfig.T_SIGMA and self.consensus_pi >= SimConfig.T_CONSENT:
            # Transcend to quantum substrate (lower uncertainty)
            self.substrate = 'quantum'
            self.uncertainty *= 0.5  # Halve uncertainty
            self.psi_eff += 0.1  # Boost efficiency
            self.recovery_half_life = t - self.recovery_half_life  # End - start for KPI
        
        # Bounded time dilation (skip if high drift)
        if self.gamma_eff > SimConfig.T_GAMMA * 0.99:
            min_term = np.min([self.gamma_eff / SimConfig.T_GAMMA, 0.99])
            dt_prime = 1 / np.sqrt(1 - min_term**2)
            if np.random.rand() > (1 / dt_prime):  # Skip prob based on dilation
                return  # Skip to simulate slowdown

        # Quarantine if high adversarial
        if self.adversarial_thinning > SimConfig.L_C:
            self.intervention_effectiveness *= 0.5  # Halve during quarantine

        # Update motifs (add new based on stimulus)
        if np.random.rand() < 0.1:
            new_symbol = np.random.choice(SYMBOLIC_CORPUS[np.random.choice(list(SYMBOLIC_CORPUS.keys()))])
            new_emb = get_bert_embedding(new_symbol)
            self.motifs.append(new_emb)

    def apply_influence(self, agents):
        """Apply influence from neighbors (v2.0 split)."""
        if self.neighbors:
            for neighbor_id in self.neighbors:
                neighbor = next((a for a in agents if a.id == neighbor_id), None)
                if neighbor and abs(self.sft_tensor - neighbor.sft_tensor) < SimConfig.INFLUENCE_THRESHOLD:
                    influence = SimConfig.INFLUENCE_STRENGTH * (neighbor.psi_eff - self.psi_eff)
                    self.psi_eff += influence
                    self.gamma_eff -= influence * 0.5

def plot_sft_tensor_static(df, agent_id, tag, group):
    """Plot SFT tensor (static for v2.0, can extend to dynamic)."""
    plt.figure(figsize=(10, 6))
    plt.plot(df['t'], df['sft_tensor'] if 'sft_tensor' in df else np.zeros(len(df['t'])), label='SFT Tensor')
    plt.title(f"SFT Tensor - Agent {agent_id} ({tag}, {group})")
    plt.xlabel("Time Step")
    plt.ylabel("Tensor Value")
    plt.legend()
    plt.grid(True)
    try:
        plt.savefig(os.path.join(SimConfig.OUTPUT_DIR, f"agent_{agent_id}_sft_tensor.png"))
    except IOError as e:
        print(f"Error saving SFT plot for agent {agent_id}: {e}")
    plt.close()

def plot_comparative_metrics(agents_dfs):
    """Generate comparative metrics plot for all agents."""
    plt.figure(figsize=(12, 8))
    for df in agents_dfs:
        plt.plot(df['t'], df['identity_strength'], label=f"Agent {df['agent_id'][0]} Identity")
    plt.title("Comparative Identity Strength Across Agents")
    plt.xlabel("Time Step")
    plt.ylabel("Identity Strength")
    plt.legend()
    plt.grid(True)
    try:
        plt.savefig(os.path.join(SimConfig.OUTPUT_DIR, "empirical_validation_comparison.png"))
    except IOError as e:
        print(f"Error saving comparative plot: {e}")
    plt.close()

def empirical_validation_report(agents_dfs):
    """Generate empirical validation report and mappings."""
    # Group analysis
    group_df = pd.concat(agents_dfs)
    group_df.to_csv(os.path.join(SimConfig.OUTPUT_DIR, "group_analysis.csv"), index=False)
    
    # Validation mapping (updated for v2.0)
    validation_mapping = {
        "identity_strength": "Self-Concept Clarity Scale (SCCS)",
        "coherence": "EEG/fMRI Fronto-Temporal Coherence",
        "curvature": "Psychodynamic Conflict Scoring",
        "memory_coherence": "Autobiographical Memory Coherence Scale",
        "belief_friction": "Cognitive Dissonance Index",
        "symbolic_recursion": "Recursive Symbolic Integration Task",
        "trauma_repair": "Post-Traumatic Growth Inventory (PTGI)",
        "neuro_symbolic_alignment": "Neurosemantic fMRI Concordance",
        "intervention_effectiveness": "Therapy Response Index",
        "symbolic_stimulus": "Lexical Semantic Shift Tasks",
        "leak_index": "Experience of Cognitive Intrusion Scale (ECIS) or Dissociation Experiences Scale (DES-II)",
        "uncertainty": "Intolerance of Uncertainty Scale (IUS)",
        "narrative_coherence_eff": "Narrative Coherence Coding Scheme (NCCS) or Coherence in Autobiographical Memory Test",
        "adversarial_thinning": "Cognitive Bias Questionnaire (CBQ) or Attributional Style Questionnaire (ASQ)"
    }
    
    try:
        pd.DataFrame(list(validation_mapping.items()), columns=['Metric', 'Instrument']).to_csv(os.path.join(SimConfig.OUTPUT_DIR, "validation_mapping.csv"), index=False)
        with open(os.path.join(SimConfig.OUTPUT_DIR, "validation_mapping.json"), 'w') as f:
            json.dump(validation_mapping, f)
    except IOError as e:
        print(f"Error saving validation mapping: {e}")

    # New v2.0: Adversarial and transcendence logs
    adversarial_df = pd.DataFrame({'adversarial_thinning': [df['adversarial_thinning'].mean() for df in agents_dfs]})
    adversarial_df.to_csv(os.path.join(SimConfig.OUTPUT_DIR, 'adversarial_psych_log.csv'), index=False)
    
    # Transcendence trajectories plot
    plt.figure(figsize=(10, 6))
    for df in agents_dfs:
        plt.plot(df['t'], df['psi_eff'], label=f"Agent {df['agent_id'][0]} Psi Eff (Substrate: {df['substrate'][0]})")
    plt.title("Transcendence Trajectories (Psi Eff over Time)")
    plt.xlabel("Time Step")
    plt.ylabel("Psi Eff")
    plt.legend()
    plt.grid(True)
    try:
        plt.savefig(os.path.join(SimConfig.OUTPUT_DIR, "transcendence_trajectories.png"))
    except IOError as e:
        print(f"Error saving transcendence plot: {e}")
    plt.close()

def plot_agent_metrics(df, agent_id, tag, group):
    """Generate grouped metric plots for an agent (updated for v2.0 metrics)."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 18))
    
    for metric in ['identity_strength', 'coherence', 'memory_coherence', 'neuro_symbolic_alignment', 'psi_eff', 'omega_eff']:
        if metric in df.columns:
            ax1.plot(df['t'], df[metric], label=metric)
    ax1.set_title(f"Identity Metrics - Agent {agent_id} ({tag}, {group})")
    ax1.set_xlabel("Time Step")
    ax1.set_ylabel("Metric Value")
    ax1.legend()
    ax1.grid(True)
    
    for metric in ['curvature', 'belief_friction', 'trauma_repair', 'symbolic_recursion', 'symbolic_entropy_delta', 'collapse_likelihood_index', 'gamma_eff', 'narrative_complexity']:
        if metric in df.columns:
            ax2.plot(df['t'], df[metric], label=metric)
    ax2.set_title(f"Trauma & Entropy Metrics - Agent {agent_id} ({tag}, {group})")
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Metric Value")
    ax2.legend()
    ax2.grid(True)
    
    # New ax3 for v2.0 metrics
    for metric in ['leak_index', 'uncertainty', 'narrative_coherence_eff', 'adversarial_thinning', 'consensus_pi', 'recovery_half_life']:
        if metric in df.columns:
            ax3.plot(df['t'], df[metric], label=metric)
    ax3.set_title(f"v2.0 Metrics (Leak, Uncertainty, Coherence, Adversarial) - Agent {agent_id} ({tag}, {group})")
    ax3.set_xlabel("Time Step")
    ax3.set_ylabel("Metric Value")
    ax3.legend()
    ax3.grid(True)
    
    plt.tight_layout()
    try:
        plt.savefig(os.path.join(SimConfig.OUTPUT_DIR, f"agent_{agent_id}_metrics.png"))
    except IOError as e:
        print(f"Error saving plot for agent {agent_id}: {e}")
    plt.close()

def setup_agent_network(agents):
    """Set up agent-to-agent influence network based on group proximity."""
    for i, agent in enumerate(agents):
        agent.neighbors = [a.id for a in agents if a.group == agent.group and a.id != agent.id]

if __name__ == "__main__":
    np.random.seed(SimConfig.RANDOM_SEED)
    agents = [
        SymbolicAgent(identity_strength=1.0, therapy_effectiveness=0.8, seed=42, tag="philosopher", group="control"),
        SymbolicAgent(identity_strength=0.9, therapy_effectiveness=0.5, seed=43, tag="war survivor", group="trauma", trauma_index=0.2),
        SymbolicAgent(identity_strength=0.7, therapy_effectiveness=0.1, seed=44, tag="dreamer", group="therapy"),
        SymbolicAgent(identity_strength=0.8, therapy_effectiveness=0.6, seed=45, tag="seer", group="symbolic_exposure"),
        SymbolicAgent(identity_strength=0.85, therapy_effectiveness=0.4, seed=46, tag="orphan", group="trauma"),
        SymbolicAgent(identity_strength=0.9, therapy_effectiveness=0.7, seed=47, tag="engineer", group="control")
    ]

    agents[0].intervention_effectiveness = 0.7
    agents[0].symbolic_stimulus = 0.6
    agents[1].intervention_effectiveness = 0.4
    agents[1].symbolic_stimulus = 0.3
    agents[2].intervention_effectiveness = 0.1
    agents[2].symbolic_stimulus = 0.2
    agents[3].intervention_effectiveness = 0.5
    agents[3].symbolic_stimulus = 0.4
    agents[4].intervention_effectiveness = 0.3
    agents[4].symbolic_stimulus = 0.25
    agents[5].intervention_effectiveness = 0.6
    agents[5].symbolic_stimulus = 0.5

    setup_agent_network(agents)

    # Initialize data dicts for each agent
    agents_data = {agent.id: {'t': [], 'identity_strength': [], 'coherence': [], 'curvature': [], 'memory_coherence': [], 'belief_friction': [], 
                              'symbolic_recursion': [], 'trauma_repair': [], 'neuro_symbolic_alignment': [], 'psi_eff': [], 'gamma_eff': [], 
                              'omega_eff': [], 'symbolic_entropy_delta': [], 'collapse_likelihood_index': [], 'narrative_complexity': [], 
                              'leak_index': [], 'uncertainty': [], 'narrative_coherence_eff': [], 'adversarial_thinning': [], 'consensus_pi': [], 
                              'recovery_half_life': [], 'substrate': []} for agent in agents}

    # Synchronous loop
    for t in range(SimConfig.STEPS):
        # Compute base metrics for all
        for agent in agents:
            agent.compute_base_metrics(t)
        
        # Apply influence for all
        for agent in agents:
            agent.apply_influence(agents)
        
        # Append data
        for agent in agents:
            data = agents_data[agent.id]
            data['t'].append(t)
            data['identity_strength'].append(agent.identity_strength)
            data['coherence'].append(agent.coherence)
            data['curvature'].append(agent.curvature)
            data['memory_coherence'].append(agent.memory_coherence)
            data['belief_friction'].append(agent.belief_friction)
            data['symbolic_recursion'].append(agent.symbolic_recursion)
            data['trauma_repair'].append(agent.trauma_repair)
            data['neuro_symbolic_alignment'].append(agent.neuro_symbolic_alignment)
            data['psi_eff'].append(agent.psi_eff)
            data['gamma_eff'].append(agent.gamma_eff)
            data['omega_eff'].append(agent.omega_eff)
            data['symbolic_entropy_delta'].append(agent.symbolic_entropy_delta)
            data['collapse_likelihood_index'].append(agent.collapse_likelihood_index)
            data['narrative_complexity'].append(agent.narrative_complexity)
            data['leak_index'].append(agent.leak_index)
            data['uncertainty'].append(agent.uncertainty)
            data['narrative_coherence_eff'].append(agent.narrative_coherence_eff)
            data['adversarial_thinning'].append(agent.adversarial_thinning)
            data['consensus_pi'].append(agent.consensus_pi)
            data['recovery_half_life'].append(agent.recovery_half_life)
            data['substrate'].append(agent.substrate)

    # Convert to dfs and save/plot
    agents_dfs = []
    for agent_id, data in agents_data.items():
        df = pd.DataFrame(data)
        df['agent_id'] = agent_id
        df['tag'] = next(a.tag for a in agents if a.id == agent_id)
        df['group'] = next(a.group for a in agents if a.id == agent_id)
        agents_dfs.append(df)
        try:
            df.to_csv(os.path.join(SimConfig.OUTPUT_DIR, f"agent_{agent_id}_log.csv"), index=False)
        except IOError as e:
            print(f"Error saving log for agent {agent_id}: {e}")
        plot_sft_tensor_static(df, agent_id, df['tag'][0], df['group'][0])
        plot_agent_metrics(df, agent_id, df['tag'][0], df['group'][0])

    empirical_validation_report(agents_dfs)