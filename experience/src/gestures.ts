import type { Gesture } from './types';

export const INTENTIONAL_GESTURES = new Set([
  'swipe_left','swipe_right','clap','wave','both_arms_up',
  'open_palm','fist','pinch','point','thumbs_up',
]);

export function isIntentionalGesture(gesture:Pick<Gesture,'name'>):boolean {
  return INTENTIONAL_GESTURES.has(gesture.name);
}

export function debugGestureLabel(gesture:Pick<Gesture,'name'>):string {
  return ['arm_raised','arms_crossed','arms_open'].includes(gesture.name)
    ? `${gesture.name} (postura)`
    : gesture.name;
}
