import { Component, type ReactNode } from "react";

export class ErrorBoundary extends Component<{ children: ReactNode; fallback?: ReactNode }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }

  render() {
    if (!this.state.failed) return this.props.children;
    if (this.props.fallback !== undefined) return this.props.fallback;
    return (
      <main className="p-8">
        <h1 role="alert">DataChef couldn’t display this page.</h1>
        <button className="underline mr-4" onClick={() => this.setState({ failed: false })}>Try again</button>
        <a className="underline" href="/">Return to workspace</a>
      </main>
    );
  }
}
