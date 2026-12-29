using System;
using IllusionPlugin;
using UnityEngine;
using Character;
using UObj = UnityEngine.Object;

[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]
[assembly: System.Reflection.AssemblyTitle("FacePort PlayHome Female Maker")]

namespace FacePort.PlayHome
{
    // No hooks, persistent settings, card writes, or modifications to the game assemblies.
    public sealed class FemaleMaker : IEnhancedPlugin
    {
        private const string Switch = "-fpPHFemaleMaker";
        private enum Step { Inactive, Boot, WaitingForEditor }
        private Step step;
        private float deadline, next, observedAt, settledAt;
        private int observed;
        private bool continuedCaution, continuedLogo, sawTitle;

        public string Name { get { return "FacePort PH Female Maker"; } }
        public string Version { get { return "1.0.0"; } }
        public string[] Filter { get { return new string[] { "PlayHome64bit" }; } }
        public void OnApplicationStart()
        {
            if (step != Step.Inactive) return;
            string[] args = Environment.GetCommandLineArgs();
            if (!String.Equals(System.IO.Path.GetFileName(Application.dataPath), "PlayHome64bit_Data",
                               StringComparison.OrdinalIgnoreCase)) return;
            foreach (string arg in args)
            {
                if (!String.Equals(arg, Switch, StringComparison.OrdinalIgnoreCase)) continue;
                step = Step.Boot;
                deadline = Time.realtimeSinceStartup + 300f;
                Note("requested; hold Esc to cancel");
                break;
            }
        }

        private static void Note(string line) { Debug.Log("[FacePort.PH] " + line); }
        private void Finish(string line) { step = Step.Inactive; Note(line); }
        private bool Settled(Scene current, float seconds, float now)
        {
            if (!current || !current.isActiveAndEnabled || current.GC == null) return false;
            if (observed != current.GetInstanceID())
            {
                observed = current.GetInstanceID();
                observedAt = now;
                Note("observed " + current.GetType().Name);
                return false;
            }
            var control = current.GC.sceneCtrl;
            return now - observedAt >= seconds && control != null && !control.IsReserve
                && !control.IsFading && !current.InFading && !current.GC.IsActiveModalUI;
        }

        public void OnUpdate()
        {
            if (step == Step.Inactive) return;
            try
            {
                float now = Time.realtimeSinceStartup;
                if (now > deadline) { Finish("timed out; automatic navigation stopped"); return; }
                if (step == Step.Boot && Input.GetKey(KeyCode.Escape)) { Finish("cancelled"); return; }
                if (now < next) return;
                next = now + .15f;
                if (step == Step.Boot) Navigate(now);
                else ObserveEditor(now);
            }
            catch (Exception e) { Finish("stopped on error: " + e); }
        }

        private void Navigate(float now)
        {
            // Only follow each intro scene's own declared transition. The warning
            // screen has no timeout of its own in the installed 5.5 player.
            var warning = UObj.FindObjectOfType<CautionScene>();
            if (warning)
            {
                if (!continuedCaution && Settled(warning, .65f, now)
                    && !String.IsNullOrEmpty(warning.nextScene))
                {
                    continuedCaution = true;
                    warning.Break();
                    warning.GC.ChangeScene(warning.nextScene, warning.nextMessage, warning.fadeOutTime);
                }
                return;
            }
            var logo = UObj.FindObjectOfType<LogoScene>();
            if (logo)
            {
                if (!continuedLogo && Settled(logo, .55f, now)
                    && !String.IsNullOrEmpty(logo.nextScene))
                {
                    continuedLogo = true;
                    logo.GC.ChangeScene(logo.nextScene, logo.nextMessage, logo.fadeOutTime);
                }
                return;
            }
            var title = UObj.FindObjectOfType<TitleScene>();
            if (!title)
            {
                if (sawTitle || UObj.FindObjectOfType<EditScene>())
                    Finish("startup was handled elsewhere; leaving current scene unchanged");
                return;
            }
            sawTitle = true;
            // The title starts its own fade, followed by delayed menu setup.
            if (!Settled(title, Mathf.Max(2.65f, title.fadeInTime + .3f), now)) return;
            if (UObj.FindObjectOfType<ScreenFade>() || GlobalData.PlayData == null) return;

            // Same in-memory default character initialization as the native title
            // menu's customization path. Disarm before invoking the game.
            step = Step.WaitingForEditor;
            deadline = now + 240f;
            string heroine = Female.HeroineName(HEROINE.RITSUKO);
            if (String.IsNullOrEmpty(heroine)) { Finish("no default heroine"); return; }
            string message = EditScene.CreateMessage(heroine, "GameStart");
            GlobalData.PlayData.Start();
            Note("requesting native EditScene");
            title.GC.ChangeScene("EditScene", message, 1f);
        }

        // Read-only readiness check. Leave all editor controls, including the
        // native title and game-start buttons, under the user's control.
        private void ObserveEditor(float now)
        {
            var scene = UObj.FindObjectOfType<EditScene>();
            if (!Settled(scene, 1f, now)) return;
            var mode = UObj.FindObjectOfType<EditMode>();
            var female = UObj.FindObjectOfType<Female>();
            if (!mode || !mode.isActiveAndEnabled || !female || female.head == null || female.body == null) return;
            if (mode.Sex != SEX.FEMALE || female.sex != SEX.FEMALE ||
                female.HeroineID != HEROINE.RITSUKO || scene.NowCharaName() != Female.HeroineName(HEROINE.RITSUKO))
            {
                Finish("different character selected; leaving editor unchanged");
                return;
            }
            if (settledAt == 0f) { settledAt = now; return; }
            if (now - settledAt < .65f) return;
            Finish("READY scene=EditScene mode=" + mode.Sex + " heroine=" + female.HeroineID
                   + " head=1 body=1 ui=active");
        }

        public void OnApplicationQuit() { step = Step.Inactive; }
        public void OnLevelWasLoaded(int level) {}
        public void OnLevelWasInitialized(int level) {}
        public void OnFixedUpdate() {}
        public void OnLateUpdate() {}
    }
}
