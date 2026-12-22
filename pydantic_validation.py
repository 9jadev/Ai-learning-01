from pydantic import BaseModel, Field, ValidationError


class User(BaseModel):
    name: str = Field(description="The user's full name",
                      examples=['Alice', 'Ali'])
    age: int = Field(description="Age of user",
                     ge=18, le=30, examples=[20, 30])


# 1. Valid data: the string '25' is coerced to the int 25,
#    and the unknown field 'id' is ignored
user = User(
    id='1',
    name='Alice',
    age='25'
)
print(user)

# 2. Invalid data: age is outside the allowed 18-30 range,
#    so Pydantic raises a ValidationError explaining what is wrong
try:
    User(name='Bob', age=45)
except ValidationError as e:
    print(e)
