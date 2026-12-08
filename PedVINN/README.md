# PedVINN

Transfer learning for FastSurferVINN whole-brain segmentation of pediatric T1-weighted MRI, with downstream corpus callosum segmentation and morphometry evaluation using a fixed FastSurfer-CC pipeline.

Current stage: establishing agreement on the study design. Implementation and training have not started.

## Research scope

- Compare the original adult-pretrained model with models fine-tuned on pediatric data.
- Evaluate whole-brain segmentation primarily through agreement with FreeSurfer-derived pseudo-reference labels.
- Evaluate anatomical accuracy separately if independent manual annotations become available. Agreement with pseudo-reference labels does not establish accuracy against manual annotations.
- Keep the FastSurfer-CC version and configuration fixed when evaluating downstream segmentation, morphometry, and processing failures.

## Version control and review

Use the existing FastSurfer repository. New commits for PedVINN work must contain changes only within `PedVINN/`.
The remote repository retains the complete FastSurfer files and history.

Use a separate branch and pull request for each modification step. Before opening a pull request, verify that both its commits and its complete diff are limited to `PedVINN/`.
Wait for explicit user approval of the pull request before starting the next modification step. Merging requires a separate explicit instruction from the user.

All documentation within `PedVINN/` must be written in English. Local documents that are not uploaded may be written in Traditional Chinese.

Local study summaries, pending decisions, and work steps are recorded in the parent directory's `.agent-work/` folder, which is ignored by FastSurfer's `.gitignore`.
Research data, participant information, model weights, and large outputs should remain outside version control. Their storage locations have yet to be decided.
