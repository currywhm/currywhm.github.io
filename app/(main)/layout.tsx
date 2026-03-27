import Navbar from '@/components/layout/Navbar'
import { getSession } from '@/lib/auth'

export default async function MainLayout({ children }: { children: React.ReactNode }) {
  const user = await getSession()
  const navUser = user ? { id: user.id, name: user.name, role: user.role, avatar: user.avatar } : null

  return (
    <div className="min-h-screen flex flex-col">
      <Navbar user={navUser} />
      <main className="flex-1 container mx-auto px-4 py-8 max-w-7xl">
        {children}
      </main>
      <footer className="border-t border-cyber-border py-6 text-center text-cyber-muted text-sm font-mono">
        <span className="text-cyber-accent">WIKI</span>BLOG &copy; {new Date().getFullYear()}
      </footer>
    </div>
  )
}
