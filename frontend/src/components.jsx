export function PageHeading({ title, children, icon: Icon, action }) {
  return <header className="page-heading"><div>
    {Icon && <span className="heading-icon"><Icon size={22} /></span>}
    <h1>{title}</h1>{children && <p>{children}</p>}
  </div>{action}</header>;
}
