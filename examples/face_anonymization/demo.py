import argparse
import paz

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pixelate faces with YuNet")
    parser.add_argument("--image_path", default=None, type=str)
    parser.add_argument("--camera", default=0, type=int)
    parser.add_argument("--H", default=480, type=int)
    parser.add_argument("--W", default=640, type=int)
    parser.add_argument("--score_thresh", default=0.3, type=float)
    parser.add_argument("--box_scale", default=1.3, type=float)
    parser.add_argument("--num_blocks", default=8, type=int)
    args = parser.parse_args()

    options = args.score_thresh, args.box_scale, args.num_blocks
    anonymize = paz.applications.AnonymizeFacesYuNet(*options)
    if args.image_path is None:
        camera = paz.Camera(args.camera)
        paz.VideoPlayer((args.H, args.W), anonymize, camera).run()
    else:
        boxes, image = anonymize(paz.image.load(args.image_path))
        paz.image.show(paz.to_numpy(image))
