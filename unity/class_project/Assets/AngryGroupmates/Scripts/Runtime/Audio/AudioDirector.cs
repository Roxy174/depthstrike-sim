using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Plays the class-demo audio set: one looping BGM, four bird-hit effects,
    /// and three voice lines (bomb, miss, combo milestone).
    ///
    /// Audio is presentation only. Hits, misses and the combo counter still
    /// come from the Python snapshot; this component never decides that any of
    /// them happened. It only reacts to events already delivered by
    /// <see cref="BattleFeedbackSystem"/> and to the authoritative combo value.
    /// </summary>
    public sealed class AudioDirector : MonoBehaviour
    {
        [Header("BGM (looping)")]
        public AudioClip bgmClip;
        [Range(0f, 1f)] public float bgmVolume = 0.35f;

        [Header("Bird hit SFX")]
        public AudioClip hitRed;
        public AudioClip hitYellow;
        public AudioClip hitBlue;
        public AudioClip hitBlack;
        [Range(0f, 1f)] public float hitVolume = 0.9f;

        [Header("Voice")]
        public AudioClip voiceBomb;
        public AudioClip voiceMiss;
        public AudioClip voiceCombo;
        [Range(0f, 1f)] public float voiceVolume = 1f;

        // One source per category so a hit never cuts off a voice line or BGM.
        private AudioSource bgmSource;
        private AudioSource hitSource;
        private AudioSource voiceSource;

        // Same-GameObject snapshot source supplies the authoritative combo.
        private ISnapshotSource source;

        // Previous combo value, used to detect a rising multiple of five.
        private int lastCombo;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void ApplySilentStartup()
        {
            if (System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "--depthstrike-mute") < 0)
                return;
            AudioListener.volume = 0f;
            Debug.Log($"[AngryGroupmates] Silent startup: AudioListener.volume={AudioListener.volume}.");
        }

        private void Awake()
        {
            bgmSource = CreateSource("BGM Source", loop: true);
            hitSource = CreateSource("Hit Source", loop: false);
            voiceSource = CreateSource("Voice Source", loop: false);
        }

        private void Start()
        {
            if (bgmClip == null)
            {
                // Missing audio must not break the demo; the visuals still run.
                Debug.LogWarning("[AngryGroupmates] AudioDirector has no BGM clip.");
                return;
            }

            bgmSource.clip = bgmClip;
            bgmSource.volume = bgmVolume;
            bgmSource.loop = true;
            bgmSource.Play();
        }

        private void Update()
        {
            // Sources can be added after this component in the editor.
            if (source == null)
            {
                source = GetComponent<ISnapshotSource>();
                if (source == null) return;
            }

            int combo = source.Adapter.Game.Combo;

            // Play only when the authoritative combo advances onto a positive
            // multiple of five. A reset to zero rearms the next milestone.
            if (combo > lastCombo && combo > 0 && combo % 5 == 0)
            {
                PlayVoice(voiceCombo);
            }

            lastCombo = combo;
        }

        /// <summary>Plays the bird-hit effect that matches the projectile kind.</summary>
        public void PlayHit(string kind)
        {
            AudioClip clip = ClipForKind(kind);
            if (clip == null || hitSource == null) return;
            hitSource.PlayOneShot(clip, hitVolume);
        }

        /// <summary>Plays the "missed a bird" voice line.</summary>
        public void PlayMiss()
        {
            PlayVoice(voiceMiss);
        }

        /// <summary>Plays the "hit the bomb" voice line.</summary>
        public void PlayBomb()
        {
            PlayVoice(voiceBomb);
        }

        /// <summary>Maps the wire kind to the four supplied bird sounds.</summary>
        private AudioClip ClipForKind(string kind)
        {
            switch (kind)
            {
                case "red_bird": return hitRed;
                case "yellow_bird": return hitYellow;
                case "blue_bird": return hitBlue;
                case "black_bird": return hitBlack;
                // Unknown kind (or a target that already despawned): use red so
                // the hit is never silent. TNT uses the bomb voice instead.
                default: return hitRed;
            }
        }

        /// <summary>Plays one voice line without interrupting another source.</summary>
        private void PlayVoice(AudioClip clip)
        {
            if (clip == null || voiceSource == null) return;
            voiceSource.PlayOneShot(clip, voiceVolume);
        }

        /// <summary>
        /// Creates a 2D audio source. The demo is mixed for the room, so
        /// spatial attenuation would only make distances inconsistent.
        /// </summary>
        private AudioSource CreateSource(string name, bool loop)
        {
            GameObject sourceObject = new GameObject(name);
            sourceObject.transform.SetParent(transform, false);

            AudioSource audioSource = sourceObject.AddComponent<AudioSource>();
            audioSource.playOnAwake = false;
            audioSource.loop = loop;
            audioSource.spatialBlend = 0f;
            return audioSource;
        }
    }
}
