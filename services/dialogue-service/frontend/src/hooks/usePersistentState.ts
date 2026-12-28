import { useEffect, useState } from 'react'

export function usePersistentState<T>(
  key: string,
  initializer: () => T,
): [T, React.Dispatch<React.SetStateAction<T>>] {
  const [state, setState] = useState<T>(() => {
    if (typeof window === 'undefined') {
      return initializer()
    }

    const rawValue = window.localStorage.getItem(key)
    if (!rawValue) {
      return initializer()
    }

    try {
      return JSON.parse(rawValue) as T
    } catch {
      return initializer()
    }
  })

  useEffect(() => {
    window.localStorage.setItem(key, JSON.stringify(state))
  }, [key, state])

  return [state, setState]
}
