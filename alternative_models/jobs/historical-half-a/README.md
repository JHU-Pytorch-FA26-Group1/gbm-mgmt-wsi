# Byte-preserved Half A generation sources

Original source commit: `aa1b02b085e887c4efbbef8601fe92ec4d396412` on `fix/hismmdm-resize-matched16000`. Source files are copied with their original relative tree under this directory and hashed in `../source_manifest.json`. This includes crop, resize matched, superseded extension and GPU check launchers plus their Python engines and design docs. These are historical archives, not a new relocated runnable package.

Use an isolated checkout of that commit and the original RunAI paths / environment variables. The launchers refer to `$BASE/gbm-mgmt-wsi`, His-MMDM weights, prepared plans and recorded code hashes; running them from an arbitrary archive path is not a reproduction. Do not overwrite currently recorded worker code. Existing upstream His-MMDM and model weights are external dependencies and remain at their recorded commits/hashes. See each workflow README for status and commands.
