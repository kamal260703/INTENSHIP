
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy import create_engine, String, Integer, Numeric, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
    Session,
    sessionmaker
)
from decimal import Decimal
import os


# 1. DATABASE CONNECTION

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER", "postgres"),
    password=os.getenv("DB_PASSWORD"),
    host="localhost",
    port=int(os.getenv("DB_PORT", "5432")),
    database="postgres"
)

engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


# 2. TABLE AS A PYTHON CLASS

class Base(DeclarativeBase):
    pass


class Employee(Base):

    __tablename__ = "emp"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True
    )

    name: Mapped[str] = mapped_column(String(50))

    age: Mapped[int] = mapped_column(Integer)

    salary: Mapped[Decimal] = mapped_column(
        Numeric(10, 2)
    )


# Create table only if it does not exist
Base.metadata.create_all(engine)


# 3. PYDANTIC MODELS

class EmployeeCreate(BaseModel):
    name: str
    age: int
    salary: Decimal


class EmployeeOut(BaseModel):
    id: int
    name: str
    age: int
    salary: Decimal

    model_config = {"from_attributes": True}


# 4. DATABASE SESSION

def get_db():
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()


# 5. FASTAPI APPLICATION

app = FastAPI()


# HOME API

@app.get("/")
def home():
    return {
        "message": "PostgreSQL SQLAlchemy API is working!"
    }


# GET ALL EMPLOYEES

@app.get("/emp", response_model=list[EmployeeOut])
def get_employees(db: Session = Depends(get_db)):

    statement = select(Employee)

    employees = db.scalars(statement).all()

    return employees


# GET EMPLOYEE BY ID

@app.get("/emp/{id}", response_model=EmployeeOut)
def get_employee(id: int, db: Session = Depends(get_db)):

    employee = db.get(Employee, id)

    if not employee:
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    return employee


#GET - EMPLOYEE BY NAME

# GET EMPLOYEE BY NAME

@app.get("/emp/name/{employee_name}", response_model=list[EmployeeOut])
def get_employee_by_name(
    employee_name: str,
    db: Session = Depends(get_db)
):

    employees = db.query(Employee).filter(
        Employee.name.ilike(employee_name)
    ).all()

    if not employees:
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    return employees



# POST - ADD NEW EMPLOYEE

@app.post("/emp", response_model=EmployeeOut, status_code=201)
def add_employee(
    data: EmployeeCreate,
    db: Session = Depends(get_db)
):

    employee = Employee(**data.model_dump())

    db.add(employee)
    db.commit()
    db.refresh(employee)

    return employee


# PUT - UPDATE EMPLOYEE

@app.put("/emp/{id}", response_model=EmployeeOut)
def update_employee(
    id: int,
    data: EmployeeCreate,
    db: Session = Depends(get_db)
):

    employee = db.get(Employee, id)

    if not employee:
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    employee.name = data.name
    employee.age = data.age
    employee.salary = data.salary

    db.commit()
    db.refresh(employee)

    return employee


# DELETE - REMOVE EMPLOYEE

@app.delete("/emp/{id}")
def delete_employee(id: int, db: Session = Depends(get_db)):

    employee = db.get(Employee, id)

    if not employee:
        raise HTTPException(
            status_code=404,
            detail="Employee not found"
        )

    db.delete(employee)
    db.commit()

    return {
        "message": "Employee deleted successfully"
    }
