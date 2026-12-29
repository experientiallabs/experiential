import { useRef, type MouseEvent, type PointerEvent } from "react";

/**
 * Props that close a modal `<dialog>` when the person clicks its backdrop. A click lands on the dialog
 * element itself only outside its content, and both the press and the release must be there, so a
 * text selection that ends outside the dialog does not close it.
 */
export function useBackdropClose(close: () => void) {
  const pressed = useRef(false);
  return {
    onPointerDown: (event: PointerEvent<HTMLDialogElement>) => { pressed.current = event.target === event.currentTarget; },
    onClick: (event: MouseEvent<HTMLDialogElement>) => {
      const outside = pressed.current && event.target === event.currentTarget;
      pressed.current = false;
      if (outside) close();
    },
  };
}
