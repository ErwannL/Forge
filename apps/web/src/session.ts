import type { UserDto } from '@forge/shared';
import { createContext, useContext } from 'react';

export interface Session {
  user: UserDto;
  logout: () => Promise<void>;
}

export const SessionContext = createContext<Session | null>(null);

export function useSession(): Session {
  const session = useContext(SessionContext);
  if (!session) throw new Error('SessionContext is missing');
  return session;
}
