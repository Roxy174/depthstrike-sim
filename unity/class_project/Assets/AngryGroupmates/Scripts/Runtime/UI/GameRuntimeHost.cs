using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using UnityEngine;
using Debug = UnityEngine.Debug;

namespace AngryGroupmates
{
    /// <summary>Owns the tracking process for the standalone Windows game.</summary>
    internal sealed class GameRuntimeHost : IDisposable
    {
        internal const string ManifestName = "DepthStrikeRuntime.json";
        private const float ConnectionTimeout = 35f;
        private const float ShutdownGrace = 5f;

        [Serializable]
        private sealed class Manifest
        {
            public string root = "runtime";
            public string python = "python/python.exe";
        }

        private readonly string manifestPath;
        private readonly bool synthetic;
        private Process worker;
        private string session;
        private float cancelAt = float.PositiveInfinity;

        internal float StartedAt { get; private set; }
        internal bool Active => worker != null;
        internal string ReplayRequest => Path.Combine(session, "review-3d.request");

        internal static GameRuntimeHost ForPlayer(string[] commandLine)
        {
            if (Application.platform != RuntimePlatform.WindowsPlayer || SkeletonReplayView.IsReplayLaunch ||
                Array.IndexOf(commandLine, "--depthstrike-review-request") >= 0)
                return null;
            string manifest = Path.GetFullPath(Path.Combine(Application.dataPath, "..", ManifestName));
            return File.Exists(manifest)
                ? new GameRuntimeHost(manifest, Array.IndexOf(commandLine, "--depthstrike-direct-demo") >= 0)
                : null;
        }

        private GameRuntimeHost(string manifestPath, bool synthetic)
        {
            this.manifestPath = manifestPath;
            this.synthetic = synthetic;
        }

        internal string Start(int port)
        {
            if (Active) return null;
            try
            {
                var manifest = JsonUtility.FromJson<Manifest>(File.ReadAllText(manifestPath));
                if (manifest == null || string.IsNullOrWhiteSpace(manifest.root) || string.IsNullOrWhiteSpace(manifest.python))
                    throw new InvalidDataException("The runtime manifest must name its root and Python executable.");
                string root = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(manifestPath), manifest.root));
                string python = Path.GetFullPath(Path.Combine(root, manifest.python));
                if (!File.Exists(python) || !Directory.Exists(Path.Combine(root, "src", "depthstrike")))
                    throw new FileNotFoundException("The game tracking runtime is missing.");
                string runs = Environment.GetEnvironmentVariable("DEPTHSTRIKE_SESSION_ROOT");
                if (string.IsNullOrWhiteSpace(runs)) runs = Path.Combine(Application.persistentDataPath, "rounds");
                session = Path.GetFullPath(Path.Combine(runs, Guid.NewGuid().ToString("N")));
                Directory.CreateDirectory(session);
                using var owner = Process.GetCurrentProcess();
                var info = new ProcessStartInfo
                {
                    FileName = python,
                    Arguments = $"-X utf8 -m depthstrike.unity_worker --session \"{session}\" --port {port} --owner-pid {owner.Id}" +
                                (synthetic ? " --source demo" : ""),
                    WorkingDirectory = root,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };
                info.EnvironmentVariables["PYTHONPATH"] = Path.Combine(root, "src");
                info.EnvironmentVariables["PYTHONUTF8"] = "1";
                worker = Process.Start(info) ?? throw new InvalidOperationException("The runtime process failed to start.");
                StartedAt = Time.unscaledTime;
                cancelAt = float.PositiveInfinity;
                Debug.Log($"[DepthStrike] Started tracking worker {worker.Id}.");
                return null;
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException ||
                                       ex is ArgumentException || ex is InvalidOperationException || ex is Win32Exception)
            {
                Debug.LogWarning($"[DepthStrike] Tracking could not start: {ex.Message}");
                return "无法启动追踪。请检查游戏文件后重试。";
            }
        }

        internal string PollError(bool connecting)
        {
            if (!Active) return null;
            if (connecting && Time.unscaledTime >= StartedAt + ConnectionTimeout && float.IsPositiveInfinity(cancelAt))
            {
                RequestStop();
                cancelAt = Time.unscaledTime + ShutdownGrace;
            }
            if (!worker.HasExited && Time.unscaledTime >= cancelAt) worker.Kill();
            if (!worker.HasExited) return null;
            try
            {
                if (!float.IsPositiveInfinity(cancelAt)) return "连接相机超时。请重新连接后重试。";
                string error = Path.Combine(session, "launch-error.txt");
                return File.Exists(error) ? File.ReadAllText(error) : "追踪已断开。请检查相机后重试。";
            }
            catch (IOException)
            {
                return "追踪已断开。请检查相机后重试。";
            }
            finally
            {
                Dispose();
            }
        }

        private void RequestStop()
        {
            try { File.WriteAllText(Path.Combine(session, "stop.request"), ""); }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
            {
                Debug.LogWarning($"[DepthStrike] Tracking could not be stopped through its session: {ex.Message}");
            }
        }

        public void Dispose()
        {
            if (!Active) return;
            if (!worker.HasExited) RequestStop();
            worker.Dispose();
            worker = null;
        }
    }
}
