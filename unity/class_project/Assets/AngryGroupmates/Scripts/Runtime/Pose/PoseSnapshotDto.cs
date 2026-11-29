using System;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Wire format v2 for one full snapshot from Python. Field names are
    /// snake_case on purpose: they match the JSON keys exactly, so JsonUtility
    /// needs no adapter attributes.
    ///
    /// Coordinates: camera space in the OpenCV convention used by
    /// depthstrike-sim — X right, Y down, Z forward, meters. Unity flips Y and
    /// transforms through the scene's "Pose Camera" before driving bones.
    /// </summary>
    [Serializable]
    public sealed class PoseSnapshotDto
    {
        public int schema_version;
        public int frame_id;
        public double timestamp_s;
        public string unit;
        public string coordinates;
        public string evidence;
        public JointDto[] joints;
        public SnapshotEventDto[] events;
        public ProjectileDto[] projectiles;
        public GameStateDto game;
        public InterceptGuidanceDto intercept;
        public SnapshotTimingDto timing;
    }

    [Serializable]
    public sealed class SnapshotTimingDto
    {
        public int source_frame_id;
        public double capture_host_s;
        public double sent_host_s;
    }

    [Serializable]
    internal struct GloveTimingState
    {
        public string state;
        public Vector3 displayed_local_m;
        public float target_error_m;
        public Vector3 target_error_camera_m;
        public float palm_rotation_error_deg;
        public bool wrist_in_view;
        public bool arm_observed;
        public bool wrist_return_pending;
        public float elbow_flexion_deg;
        public Vector3 elbow_local_m;
        public float elbow_anchor_weight;
        public float sleeve_flexion_deg;
        public Vector3 sleeve_elbow_viewport;
        public Vector3 sleeve_elbow_camera_m;
        public string sleeve_elbow_source;
        public float upper_arm_length_m;
        public float forearm_length_m;
        public float arm_reach_residual_m;
    }

    /// <summary>Optional guidance for DepthStrike rounds. Older snapshots omit it.</summary>
    [Serializable]
    public sealed class InterceptGuidanceDto
    {
        public string status;
        public string phase;
        public string hand;
        public string kind;
        public string layer;
        public int levels;
        public string feedback;
        public string feedback_hand;
        public string tracking_reason;
        public string left_depth_warning;
        public string right_depth_warning;
        public string timeout_reason;
        public float next_target_s;
        public string wave;
        public string next_kind;
        public float[] body_offset_m;
        public string body_tracking;
        public string calibration;
        public string control_mode;
        public float[] left_wrist_m;
        public float[] right_wrist_m;
        public float[] left_wrist_visual_m;
        public float[] right_wrist_visual_m;
        public float[] left_hand_forward;
        public float[] left_hand_dorsal;
        public float[] right_hand_forward;
        public float[] right_hand_dorsal;
        public float[] left_target_depth_delta_m;
        public float[] right_target_depth_delta_m;
        public float[] left_elbow_m;
        public float[] right_elbow_m;
        public float[] left_shoulder_m;
        public float[] right_shoulder_m;
        public bool product_round;
        public int round_number;
        public bool incoming_balls;
        public bool strike_required;
        public string strike_phase;
        public StrikeGuideDto strike_guide;
        public int blocks;
        public int active_hits;
        public int bombs_hit;
        public string opportunity_side;
        public string result;
        public float[] reference_near_m;
        public float[] reference_far_m;
        public InteractionCentersDto interaction_centers;
        public StrikeFormSummaryDto strike_form;
        public PracticeDto practice;
        public ArmPresentationDto arm_display;
    }

    [Serializable]
    public sealed class StrikeGuideDto
    {
        public int target_id;
        public float[] aim_m;
        public float visual_radius_m;
        public string phase;
        public string feedback;
    }

    [Serializable]
    public sealed class StrikeFormSummaryDto
    {
        public bool enabled;
        public bool scored;
        public bool game_score;
        public int evaluated;
        public int total_strikes;
        public int bonus;
        public float mean_quality = -1f;
        public StrikeFormSubscoresDto mean_subscores;
    }

    [Serializable]
    public sealed class StrikeFormSubscoresDto
    {
        public float elbow_angle = -1f;
        public float elbow_height = -1f;
        public float fist_trajectory = -1f;
    }

    [Serializable]
    public sealed class InteractionCentersDto
    {
        public float[] left;
        public float[] right;
    }

    [Serializable]
    public sealed class ArmPresentationDto
    {
        public ArmChainDto left;
        public ArmChainDto right;
        public float[] torso_m;
    }

    [Serializable]
    public sealed class ArmChainDto
    {
        public float[] shoulder_m;
        public float[] elbow_m;
        public float[] observed_elbow_m;
        public float[] predicted_elbow_m;
        public float[] wrist_m;
        public float[] arm_lengths_m;
        public float[] elbow_bend_dir;
        public float elbow_anchor_weight;
        public string shoulder_state;
        public string elbow_state;
        public string wrist_state;
        public bool short_depth_return;
        public float measured_age_s;
    }

    [Serializable]
    public sealed class PracticeDto
    {
        public PracticeHandDto left;
        public PracticeHandDto right;
        public PracticeMarkerDto[] markers;
    }

    [Serializable]
    public sealed class PracticeHandDto
    {
        public string state;
        public float depth_m;
        public string marker;
        public string reason;
    }

    [Serializable]
    public sealed class PracticeMarkerDto
    {
        public string name;
        public float[] position;
    }

    /// <summary>One tracked joint. Position is [x, y, z] in capture-camera meters.</summary>
    [Serializable]
    public sealed class JointDto
    {
        public string name;
        public float[] position;
        public float confidence;
    }

    /// <summary>One gameplay event judged by Python. Unity only plays effects.</summary>
    [Serializable]
    public sealed class SnapshotEventDto
    {
        public int id;
        public string type;
        public float[] position;
        public string hand;
        public int target_id;
        public int points;
    }

    /// <summary>One bird or TNT box; position is camera space, rotation is reserved.</summary>
    [Serializable]
    public sealed class ProjectileDto
    {
        public int id;
        public string kind;
        public float[] position;
        public float[] rotation;
        public float radius_m;
        public bool alive;
    }

    /// <summary>Authoritative game counters from Python; Unity only displays them.</summary>
    [Serializable]
    public sealed class GameStateDto
    {
        public string state;
        public int hearts;
        public int score;
        public int combo;
        public float remaining_s;
    }
}
