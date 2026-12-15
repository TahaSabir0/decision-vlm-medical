"""Train arm B or C: OneJev's train.sft with this project's patches (imj.patches). All sft.py flags pass
through unchanged; the launcher (jobs/train_arm.sh) pins every one of them explicitly.

  PYTHONPATH=$IMJ/OneJev:<repo> python -m imj.train --model ... --train ... --multimodal ...
"""
import sys

from imj import patches


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--multimodal" not in argv:
        raise SystemExit("ImageMedJev rows carry images: pass --multimodal")
    patches.install(blank_images=False)
    from train import sft

    return sft.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
