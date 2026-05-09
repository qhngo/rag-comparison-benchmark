import { createContext, useContext } from "react";

interface TurnContextValue {
  currentTurnId: string | null;
  setCurrentTurnId: (id: string | null) => void;
}

export const TurnContext = createContext<TurnContextValue>({
  currentTurnId: null,
  setCurrentTurnId: () => undefined,
});

export function useTurnContext(): TurnContextValue {
  return useContext(TurnContext);
}
