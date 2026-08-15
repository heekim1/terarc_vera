import { type ReactNode } from "react";
import {
  EventType,
  type EventMessage,
  type AuthenticationResult,
} from "@azure/msal-browser";
import { MsalProvider } from "@azure/msal-react";
import { msalInstance } from "./msalInstance";

const instance = msalInstance;
if (instance) {
  instance.addEventCallback((event: EventMessage) => {
    if (event.eventType === EventType.LOGIN_SUCCESS && event.payload) {
      const payload = event.payload as AuthenticationResult;
      instance.setActiveAccount(payload.account);
    }
  });
}

interface AuthProviderProps {
  children: ReactNode;
}

export default function AuthProvider({ children }: AuthProviderProps) {
  if (!instance) {
    return <>{children}</>;
  }
  return <MsalProvider instance={instance}>{children}</MsalProvider>;
}
