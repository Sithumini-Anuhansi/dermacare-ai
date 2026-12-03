import { useState } from 'react'
import { Button, Drawer, Grid, Layout, Menu } from 'antd'
import { MenuOutlined } from '@ant-design/icons'
import { Outlet, useLocation, useNavigate } from 'react-router-dom'
import { NAV_ITEMS } from '../../constants/navigation'
import { colors } from '../../theme'

const { Sider, Header, Content } = Layout

function Brand() {
  return (
    <div style={{ padding: '16px 16px 8px', textAlign: 'center' }}>
      <img
        src="/dermacare-logo.png"
        alt="DermaCare AI - Scan, Understand, Care"
        style={{ width: '100%', maxWidth: 190, height: 'auto' }}
      />
    </div>
  )
}

function NavMenu({ onNavigate }) {
  const { pathname } = useLocation()
  const navigate = useNavigate()

  // Highlight the parent item for nested paths, e.g. /screening/new.
  const selected =
    NAV_ITEMS.filter((i) => i.key !== '/' && pathname.startsWith(i.key)).map((i) => i.key)[0] ??
    (pathname === '/' ? '/' : '')

  return (
    <Menu
      mode="inline"
      selectedKeys={[selected]}
      items={NAV_ITEMS}
      style={{ borderInlineEnd: 'none', fontWeight: 500 }}
      onClick={({ key }) => {
        navigate(key)
        onNavigate?.()
      }}
    />
  )
}

export default function AppLayout() {
  const screens = Grid.useBreakpoint()
  const isDesktop = screens.lg ?? true
  const [drawerOpen, setDrawerOpen] = useState(false)

  return (
    <Layout style={{ minHeight: '100vh' }}>
      {isDesktop ? (
        <Sider
          width={240}
          theme="light"
          style={{
            borderInlineEnd: `1px solid ${colors.border}`,
            position: 'sticky',
            top: 0,
            height: '100vh',
            overflow: 'auto',
          }}
        >
          <Brand />
          <NavMenu />
        </Sider>
      ) : (
        <>
          <Drawer
            placement="left"
            open={drawerOpen}
            onClose={() => setDrawerOpen(false)}
            size={260}
            styles={{ body: { padding: 0 } }}
            closable={false}
          >
            <Brand />
            <NavMenu onNavigate={() => setDrawerOpen(false)} />
          </Drawer>
        </>
      )}
      <Layout>
        {!isDesktop && (
          <Header
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 12,
              padding: '0 16px',
              borderBottom: `1px solid ${colors.border}`,
              position: 'sticky',
              top: 0,
              zIndex: 10,
            }}
          >
            <Button
              type="text"
              aria-label="Open navigation"
              icon={<MenuOutlined />}
              onClick={() => setDrawerOpen(true)}
            />
            <img src="/dermacare-logo.png" alt="DermaCare AI" style={{ height: 40 }} />
          </Header>
        )}
        <Content style={{ padding: isDesktop ? 32 : 16 }}>
          <div style={{ maxWidth: 1100, margin: '0 auto' }}>
            <Outlet />
          </div>
        </Content>
      </Layout>
    </Layout>
  )
}
