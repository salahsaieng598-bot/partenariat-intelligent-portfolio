import { Component, type ErrorInfo, type ReactNode } from 'react'
import { TriangleAlert } from 'lucide-react'

import { Button } from '@/components/ui/button'

interface ErrorBoundaryProps {
  children: ReactNode
}

interface ErrorBoundaryState {
  error: Error | null
}

export class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { error: null }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Interface error boundary a capture une erreur', error, info)
  }

  handleReset = (): void => {
    this.setState({ error: null })
  }

  render(): ReactNode {
    if (this.state.error) {
      return (
        <div className="flex min-h-screen items-center justify-center p-6">
          <div className="bg-card w-full max-w-md rounded-xl border p-8 text-center shadow-xs">
            <div className="bg-destructive/10 text-destructive mx-auto mb-4 flex size-12 items-center justify-center rounded-full">
              <TriangleAlert className="size-6" />
            </div>
            <h1 className="text-lg font-semibold">Une erreur est survenue</h1>
            <p className="text-muted-foreground mt-2 text-sm">
              L'interface a rencontre un probleme inattendu. Vous pouvez
              reessayer sans perdre votre session.
            </p>
            <pre className="bg-muted text-muted-foreground mt-4 max-h-32 overflow-auto rounded-md p-3 text-left font-mono text-xs">
              {this.state.error.message}
            </pre>
            <Button className="mt-6 w-full" onClick={this.handleReset}>
              Reessayer
            </Button>
          </div>
        </div>
      )
    }

    return this.props.children
  }
}
