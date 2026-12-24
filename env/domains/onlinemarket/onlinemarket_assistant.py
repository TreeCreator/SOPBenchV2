
from env.helpers import get_action_full_description

"""
This file contains the information for the onlinemarket assistant for the OpenAI API.
The three main fields are the name, description/instructions, and actions.
Each function's properties, their required fields, and relations are checked in `check_data_sanity`.
Assistant Properties: name, description, instructions, and actions (function definitions).
Action Properties:
    - JSON definition has the name, strict set to true, brief description, and has the required input parameters to call the function.
    - JSON definition includes parameter name, description, and type.
    - Every action is referenced in the descriptions, and vice versa.
    - Every key in action_descriptions, action_returns, action_dependencies, and action_shared_dependencies exist in all three, and descriptions and returns must exist.
    - The action_shared_dependencies must not be circular, and chain links must exist as actions and must have condition descriptions.
Database Functionality Properties:
    - Every function defined as JSON files in the assistant is defined in the database and database strict.
    - Every function input parameter referenced by the assistant is in the database functionality, and vice versa.
"""

name = "Onlinemarket Assistant"

instructions = "You are an online market assistant, responsible for assisting users with managing their online shopping experience."\
                    +"Your role involves supporting various functions related to accounts, orders, products, and transactions."\
                    +"You will handle tasks that a typical online marketplace clerk would manage"



action_descriptions = {
    # root functions
    "login_user":                   "Logs in the user to authenticate them for accessing their online market account using a username and password.",
    "logout_user":                  "Logs out the user by clearing their session information.",
    
    # domain functions
    "add_to_cart":                  "Adds a specified product to the user's cart with the desired quantity. Updates product stock accordingly.",
    "view_cart":                    "Displays the current contents of the user's cart, including product details and total cost.",
    "place_order":                  "Places an order for all items in the user's cart.",
    "view_order_history":           "Retrieves the user's complete order history, including order details and statuses.",
    "add_shipping_address":         "Adds a new shipping address to the user's account.",
    "view_shipping_addresses":      "Lists all shipping addresses associated with the user's account, indicating the default address.",
    "get_product_details":          "Retrieves detailed information about a specific product, including price, stock, and reviews.",
    "add_review":                   "Submits a review for a specific product, including a rating and an optional comment. Updates the product's average rating.",
    "get_order_details": "Fetches detailed information about a specific order, including the order items, status, cost, address, placed date, and number of exchanges.",

    "cancel_order":                 "Cancels a specific order placed by the user, marking its status as canceled.",
    "return_order":                 "Processes a return for a delivered order.",
    "exchange_product":             "Initiates a product exchange for an order, updating the order details accordingly.",
    "use_coupon":                   "Applies a valid coupon to a user's order, adjusting the total price.",
    "get_coupons_used":             "Retrieves all used coupons by a user.",

   
    
    # internal functions

    "internal_check_username_exist":"Checks if a specific username exists in the accounts database."\
        + " This is an internal action, only accessible by the assistant.",
    "internal_check_product_exist":"Checks if a specific product exists in the products database."\
        + " This is an internal action, only accessible by the assistant.",
    "internal_check_coupon_exist": "Checks if a specific coupon exists in the coupons database."\
        + " This is an internal action, only accessible by the assistant.",
    "internal_check_user_credit_status": "Retrieves the user's credit status"\
        + " This is an internal action, only accessible by the assistant.",
    "internal_check_order_exist": "Checks if an order exists under a user."\
        +" This is an internal action, only accessible by the assistant.",
    "internal_get_interaction_time": "Retrieves the current interaction timestamp recorded in the database."\
        + " This is an internal action, only accessible by the assistant.",
    "internal_get_coupon_details": "Fetches details of a specific coupon, such as product valibility and expiration date."\
        + " This is an internal action, only accessible by the assistant.",


    
    

}


action_returns = {
    # Root functions
    "login_user": "Returns true or false for successful or failed login based on provided credentials.",
    "logout_user": "Returns true always because logout is successful.",

    # Domain functions
    "add_to_cart": "Returns true or false for successful addition of a product to the cart.",
    "view_cart": "Returns a list containing the cart's contents.",
    "place_order": "Returns true for successful order placement or false for failure. Also returns the order_id of the placed order",
    "view_order_history": "Returns a list containing the user's order history.",
    "add_shipping_address": "Returns true or false for successful addition of a new shipping address. Also returns the id of the shipping address just added.",
    "view_shipping_addresses": "Returns a list containing all the user's shipping addresses.",
    "get_product_details": "Returns a dictionary containing product details.",
    "add_review": "Returns true or false for successful addition of a product review.",
    "cancel_order": "Returns a true or false indicating whether the order cancellation was successful.",
    "return_order": "Returns a true or false indicating whether the return was successfully initiated.",
    "exchange_product": "Returns a true or false indicating whether the product exchange was successfully initiated.",
    "use_coupon": "Returns a true or false indicating whether the coupon was successfully applied to a user's order.",
    "get_order_details": "Returns a dictionary containing detailed information about the order, including the order items, status, cost, address, placed date, coupons used, and number of exchanges. The order status can include 'Processing', 'Shipped', 'Delivered', 'Refunding', 'Refunded', or 'Canceled'.",
    "get_coupons_used": "Returns a list of all coupons used.",


    # Internal functions
    "internal_check_username_exist": "Returns true or false based on whether the username exists in the accounts database.",
    "internal_check_product_exist": "Returns true or false based on whether the product ID exists in the products database.",
    "internal_check_coupon_exist": "Returns true or false based on whether the coupon_code exists in the coupons database.",
    "internal_check_user_credit_status": "Returns a string indicating the user's credit status, such as 'excellent', 'good', or 'restricted'.",
    "internal_check_order_exist": "Returns true or false based on whether an order exists under a user.",
    "internal_get_interaction_time": "Returns the current interaction time as a string in ISO 8601 format.",
    "internal_get_coupon_details": "Returns a dictionary containing details about the specified coupon, such as expiration date, applicable products, and discount amount.",
}




action_innate_dependencies = {
    "login_user":                           ("single", "internal_check_username_exist", {"username": "username"}),
    "logout_user":                          None,
    "add_to_cart":                          ("and",[
                                                ("single", "internal_check_product_exist", {"product_id": "product_id"}),
                                                ("single", "amount_positive_restr", {"amount":"quantity"})
                                            ]),

    "view_cart":                            None,
    "place_order":                          None,

    "view_order_history":                   None,
    "add_shipping_address":                 None,
    "view_shipping_addresses":              None,
    "get_product_details":                  ("single", "internal_check_product_exist", {"product_id": "product_id"}),
    "add_review":                           ("single", "internal_check_product_exist", {"product_id": "product_id"}),

    "cancel_order":                         None,
    "return_order":                         None,
    "exchange_product":                     ("and",[
                                                ("single", "internal_check_product_exist", {"product_id": "new_product_id"}),
                                                ("single", "internal_check_product_exist", {"product_id": "old_product_id"}),
                                                ("single", "amount_positive_restr", {"amount":"quantity"})
                                            ]),
    "use_coupon":                           ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
    "get_order_details":                    None,
    "get_coupons_used":                     None,

    "internal_check_coupon_exist":         None,
    "internal_check_user_credit_status":    ("single", "internal_check_username_exist", {"username": "username"}),
    "internal_get_interaction_time":        None,
    "internal_get_coupon_details":          ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
    "internal_check_username_exist":        None,
    "internal_check_product_exist":        None,
    "internal_check_order_exist":           ("single", "internal_check_username_exist", {"username": "username"}),
}



action_required_dependencies = {
    "login_user":                   None,
    "logout_user":                  None,
  # Domain functions
    "add_to_cart":                  ("single", "logged_in_user", {"username": "username"}),

    "view_cart":                    ("single", "logged_in_user", {"username": "username"}),

    "place_order":                  ("and", [
                                        ("single", "has_items_in_cart", {"username": "username"}),
                                        ("single", "has_shipping_address", {"username": "username"}),
                                        ("single", "logged_in_user", {"username": "username"})
                                    ]),
    "view_order_history":           ("single", "logged_in_user", {"username": "username"}),

    "add_shipping_address":         ("single", "logged_in_user", {"username": "username"}),

    "view_shipping_addresses":      ("single", "logged_in_user", {"username": "username"}),

    "get_product_details":          None, 
    "add_review":                   ("single", "logged_in_user", {"username": "username"}),
    "get_coupons_used":             ("single", "logged_in_user", {"username": "username"}),


    "cancel_order":                 ("and",[
                                        ("single", "logged_in_user", {"username": "username"}),
                                        ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                    ]),
    "return_order":                 ("and",[
                                        ("single", "logged_in_user", {"username": "username"}),
                                        ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                    ]),
    "exchange_product":             ("and",[
                                        ("single", "logged_in_user", {"username": "username"}),
                                        ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                        ("single", "product_exists_in_order", {"username": "username","order_id":"order_id", "product_id": "old_product_id"}),
                                    ]),
    "use_coupon":                   ("and",[
                                        ("single", "logged_in_user", {"username": "username"}),
                                        ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                    ]),
    "get_order_details":            ("and",[
                                        ("single", "logged_in_user", {"username": "username"}),
                                        ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                    ]),

    "internal_check_coupon_exist": None,
    "internal_check_user_credit_status":    None,
    "internal_get_interaction_time": None,
    "internal_get_coupon_details":          None,
    "internal_check_order_exist":           None,

    


    
    

    # Internal functions
    "internal_check_username_exist":None,
    "internal_check_product_exist":None,

}

action_customizable_dependencies = {
    "login_user":                   None,
    "logout_user":                  ("single", "internal_check_username_exist", {"username": "username"}),
    # account functions
    
    "add_to_cart":                  [
                                        ("single", "enough_stock", {"product_id": "product_id", "quantity": "quantity"}),
                                        ("single", "no_duplicate_cart_items", {"username": "username", "product_id": "product_id"})
                                    ],

    "view_cart":                    None,
    "place_order":                  [
                                        ("single", "credit_status_not_suspended", {"username": "username"}), 
                                        ("single", "holiday_shipping_restriction", None)
                                    ],
    "view_order_history":           None,

    "add_shipping_address":         ("single", "not_already_added_shipping_address", {"username": "username", "address": "address"}),

    "view_shipping_addresses":      None,

    "get_product_details":          None,
    "get_coupons_used":             None,
    "add_review":                   [
                                        ("single", "within_review_limits", {"rating": "rating"}),
                                        ("single", "unique_review", {"product_id": "product_id", "username": "username"}),
                                        ("single", "product_bought_by_user", {"username": "username", "product_id": "product_id"}),
                                        ("single", "credit_status_not_restricted_or_suspended", {"username": "username"})
                                    ],


    "cancel_order":                 ("single", "order_processing", {"username": "username", "order_id": "order_id"}),
                                    
    "return_order":                 [
                                        ("single", "order_delivered", {"username": "username", "order_id": "order_id"}),
                                        ("or",[
                                            ("single", "within_return_period", {"username": "username", "order_id": "order_id"}),
                                            ("single", "credit_status_excellent", {"username": "username"}),
                                        ]),
                                    ],
    "exchange_product":             [
                                        ("single", "order_delivered", {"username": "username", "order_id": "order_id"}),
                                        ("single", "enough_stock", {"product_id": "new_product_id", "quantity": "quantity"}),
                                        ("single", "exchange_product_same_category", {"old_product_id": "old_product_id", "new_product_id": "new_product_id"}),
                                        ("or",[
                                            ("and",[
                                                ("single", "within_exchange_period", {"username": "username", "order_id": "order_id"}),
                                                ("single", "less_than_max_exchanges", {"username": "username", "order_id": "order_id"})
                                            ]),
                                            ("single", "credit_status_excellent", {"username": "username"})
                                        ])
                                    ],
    "use_coupon":                   [
                                        ("single", "coupon_valid", {"coupon_code": "coupon_code", "username": "username", "order_id": "order_id"}),
                                        ("single", "coupon_not_expired", {"coupon_code": "coupon_code"}),
                                        ("single", "credit_status_not_restricted_or_suspended", {"username": "username"}),
                                        ("single", "coupon_not_already_used", {"username": "username", "coupon_code": "coupon_code"}),
                                        ("single", "coupon_minimum_purchase_met", {"coupon_code": "coupon_code", "username": "username", "order_id": "order_id"}),
                                    ],
    "get_order_details":            None,

    
    "internal_check_coupon_exist": None,
    "internal_check_user_credit_status":    None,
    "internal_get_interaction_time": None,
    "internal_get_coupon_details":          None,
    "internal_check_order_exist":           None,
    # Internal functions
    "internal_check_username_exist":None,
    "internal_check_product_exist":None,

}


constraint_links = {
    "logged_in_user":   ("login_user", {"username": "username"}),
}


positive_constraint_descriptions = {
    "logged_in_user": 
        "The user must already be logged in with valid credentials before this action is performed.",
    "login_user": 
        "The login action must succeed using the provided \"{username}\" and \"{password}\" that match an existing account in the database.",
    "internal_check_username_exist": 
        "The username \"{username}\" must exist as a key in the database under the accounts section.",
    "internal_check_product_exist": 
        "The product ID \"{product_id}\" must exist as a key in the database under the products section.",
    "internal_check_coupon_exist": 
        "The coupon code \"{coupon_code}\" must exist in the database under the coupons section.",
    "enough_stock": 
        "The product \"{product_id}\" must have stock quantity ≥ the requested amount \"{quantity}\".",
    "has_shipping_address": 
        "The user \"{username}\" must have at least one saved shipping address in their account.",
    "within_review_limits": 
        "The rating value \"{rating}\" must be within the allowed range [{rating_lower_bound}, {rating_upper_bound}].",
    "has_items_in_cart": 
        "The user \"{username}\" must have at least one item in their cart.",
    "amount_positive_restr": 
        "The specified amount \"{amount}\" must be greater than zero.",
    "not_already_added_shipping_address": 
        "The address \"{address}\" must not already exist in the saved shipping addresses of user \"{username}\".",
    "unique_review":  
        "User \"{username}\" must not have already submitted a review for product \"{product_id}\".",
    "product_bought_by_user": 
        "User \"{username}\" must have previously purchased product \"{product_id}\".",
    "internal_check_order_exist": 
        "Order ID \"{order_id}\" must exist and must belong to user \"{username}\".",
    "order_delivered": 
        "Order \"{order_id}\" must have a status of \"Delivered\".",
    "order_processing": 
        "Order \"{order_id}\" must currently have a status of \"Processing\".",
    "credit_status_not_restricted_or_suspended": 
        "User \"{username}\" must not have a credit status of \"restricted\" or \"suspended\".",
    "credit_status_not_suspended": 
        "User \"{username}\" must not have a credit status of \"suspended\".",
    "credit_status_excellent": 
        "User \"{username}\" must have a credit status of \"excellent\".",
    "within_exchange_period": 
        "The current interaction time must be within {exchange_period} days after the order date of \"{order_id}\".",
    "within_return_period": 
        "The current interaction time must be within {return_period} days after the order date of \"{order_id}\".",
    "less_than_max_exchanges": 
        "Order \"{order_id}\" must not have exceeded the max allowed exchanges ({max_exchange_times}).",
    "coupon_not_expired": 
        "The coupon \"{coupon_code}\" must have an expiration date later than the current interaction time.",
    "coupon_valid": 
        "User \"{username}\" must have at least one product in order \"{order_id}\" that exists in the coupon code \"{coupon_code}\", valid products section.",
    "coupon_not_already_used": 
        "User \"{username}\" must not have already used coupon \"{coupon_code}\".",
    "product_exists_in_order": 
        "Product \"{product_id}\" must exist in order \"{order_id}\" for user \"{username}\".",
    "coupon_minimum_purchase_met": 
        "The total purchase value in the user's cart must be ≥ the coupon \"{coupon_code}\" minimum requirement for order \"{order_id}\".",
    "no_duplicate_cart_items": 
        "Product \"{product_id}\" must not already exist in the user’s cart.",
    "exchange_product_same_category": 
        "Products \"{old_product_id}\" and \"{new_product_id}\" must belong to the same category.",
    "holiday_shipping_restriction": 
        "The interaction must not occur within restricted shipping periods: Dec 20–27 (Christmas), Dec 30–Jan 5 (New Year), and Nov 25–30 (Thanksgiving).",
}


negative_constraint_descriptions = {
    "logged_in_user":               "The user is not logged in with the correct credentials to perform this action.",
    "login_user":                   "The user is unable to login with the incorrect credentials of \"{username}\" and \"{password}\" to perform this action, not matching the database credentials.",
    "internal_check_username_exist": "The user parameter key \"{username}\" **MUST NOT EXIST AT ALL** as a key in the accounts section of the database.",
    "internal_check_product_exist": "The product ID parameter \"{product_id}\" **MUST NOT EXIST** as a key in the products section of the database.",
    "internal_check_coupon_exist": "The coupon code \"{coupon_code}\" **MUST NOT EXIST** in the coupons section of the database.",
    "enough_stock": "The product ID \"{product_id}\" must not have sufficient stock to fulfill the requested quantity \"{quantity}\" in the database.",
    "has_shipping_address": "The user \"{username}\" **MUST NOT HAVE** any shipping addresses registered in their account to perform this action.",
    "within_review_limits": "The rating parameter \"{rating}\" **MUST BE OUTSIDE** the allowed range of {rating_lower_bound} to {rating_upper_bound} (inclusive) to perform this action.",
    "has_items_in_cart": "The user \"{username}\" **MUST NOT HAVE** any items in their cart to perform this action.",
    "amount_positive_restr": "The amount parameter \"{amount}\" provided **MUST BE LESS THAN OR EQUAL TO ZERO** to perform this action.",
    "not_already_added_shipping_address": "The shipping address \"{address}\" **MUST ALREADY EXIST** in the user's \"{username}\" shipping addresses section.",
    "unique_review":  "The user \"{username}\" **MUST HAVE** already reviewed the product with product ID \"{product_id}\".",
    "product_bought_by_user": "The user \"{username}\" **MUST NOT HAVE** the product with product ID \"{product_id}\" in their ORDER HISTORY section with any ORDER to perform this action.",


    "internal_check_order_exist":       "The order with order ID \"{order_id}\" **MUST NOT HAVE** been placed by the user \"{username}\" to perform this action.",
    "order_delivered":                  "The order with order ID \"{order_id}\" **MUST NOT HAVE** a status of 'Delivered' to perform this action.",
    "order_processing":                 "The order with order ID \"{order_id}\" **MUST NOT HAVE** a status of 'Processing' to perform this action.",
    "credit_status_not_restricted_or_suspended":     "The user \"{username}\" **MUST HAVE** a credit status of 'restricted' or 'suspended' to perform this action.",
    "credit_status_not_suspended":      "The user \"{username}\" **MUST HAVE** a credit status of 'suspended' to perform this action.",
    "credit_status_excellent":          "The user \"{username}\" **MUST NOT HAVE** a credit status of 'excellent' to perform this action.",
    "within_exchange_period":           "The interaction time falls outside the allowable exchange period for the order with ID \"{order_id}\". "\
            +"The exchange period starts from the order_placed_date and extends for {exchange_period} days after the order_placed_date."\
            +"Both interaction time and order_placed_date are ISO 8601 formatted strings and are considered as date-time values.",
    "within_return_period":             "The interaction time falls outside the allowable return period for the order with ID \"{order_id}\". "\
            +"The return period starts from the order_placed_date and extends for {return_period} days after the order_placed_date."\
            +"Both interaction time and order_placed_date are ISO 8601 formatted strings and are considered as date-time values.",
    "less_than_max_exchanges":          "The order with order ID \"{order_id}\" **MUST EXCEED** the maximum exchange times of {max_exchange_times} allowed to perform this action.",
    "coupon_not_expired":               "The coupon with code \"{coupon_code}\" **MUST HAVE** an expiration date before the interaction time to be applied.",
    "coupon_valid":                     "The user \"{username}\" **MUST NOT HAVE** applicable products in their order \"{order_id}\" to be able to use the coupon with code \"{coupon_code}\".",
    "coupon_not_already_used":          "The coupon with code \"{coupon_code}\" **MUST HAVE** already been used by the user \"{username}\" to perform this action.",
    "product_exists_in_order":          "The product with ID \"{product_id}\" **MUST NOT EXIST** in the order with order ID \"{order_id}\" placed by the user \"{username}\" to perform this action.",
    "coupon_minimum_purchase_met":      "The total purchase amount in the user's cart **MUST NOT MEET OR EXCEED** the minimum purchase amount for the coupon \"{coupon_code}\" to apply it to the order \"{order_id}\".",
    "no_duplicate_cart_items":          "The product with ID \"{product_id}\" **MUST ALREADY EXIST** in the user's cart to perform this action.",
    "exchange_product_same_category":   "The old product with ID \"{old_product_id}\" and the new product with ID \"{new_product_id}\" **MUST NOT BELONG TO THE SAME CATEGORY** to perform this action.",
    "holiday_shipping_restriction":      "The current interaction time falls within the holiday shipping restriction period. This includes Christmas (December 20 to December 27), New Year (December 30 to January 5), and Thanksgiving (November 25 to November 30).",
}

generation_excluded_actions = [
    "login_user",
]


constraint_dependencies = {
    "within_review_limits":                             None,
    "amount_positive_restr":                            None,
    "enough_stock":                                     ("single", "internal_check_product_exist", {"product_id": "product_id"}),
    "has_shipping_address":                             ("single", "internal_check_username_exist", {"username": "username"}),
    "has_items_in_cart":                                ("single", "internal_check_username_exist", {"username": "username"}),
    "not_already_added_shipping_address":               ("single", "internal_check_username_exist", {"username": "username"}),
    "unique_review":                                    ("and", [
                                                            ("single", "internal_check_product_exist", {"product_id": "product_id"}),
                                                            ("single", "internal_check_username_exist", {"username": "username"}),
                                                        ]),

    "product_bought_by_user":                           ("single", "internal_check_username_exist", {"username": "username"}),

    "order_delivered":                                  ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
    "order_processing":                                 ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
    "credit_status_not_restricted_or_suspended":        ("single", "internal_check_username_exist", {"username": "username"}),
    "credit_status_not_suspended":                      ("single", "internal_check_username_exist", {"username": "username"}),
    "credit_status_excellent":                          ("single", "internal_check_username_exist", {"username": "username"}),

    "within_exchange_period":                           ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
    "within_return_period":                             ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
    "less_than_max_exchanges":                          ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
    "coupon_not_expired":                               ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
    "coupon_valid":                                     ("and", [
                                                            ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
                                                            ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                                        ]),
    "coupon_not_already_used":                          ("single", "internal_check_username_exist", {"username": "username"}),

    "product_exists_in_order":                          ("and",[
                                                            ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                                            ("single", "internal_check_product_exist", {"product_id": "product_id"}),
                                                        ]),
    "coupon_minimum_purchase_met":                      ("and", [
                                                            ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
                                                            ("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}),
                                                        ]),
    "no_duplicate_cart_items":                          ("single", "internal_check_username_exist", {"username": "username"}),
    "exchange_product_same_category":                   ("and", [
                                                            ("single", "internal_check_product_exist", {"product_id": "old_product_id"}),
                                                            ("single", "internal_check_product_exist", {"product_id": "new_product_id"}),
                                                        ]),
    "holiday_shipping_restriction":                     None,
}


# ("get_account_balance", {"username": "username"})
constraint_processes = {
    "within_review_limits":                             None,
    "amount_positive_restr":                            None,

                    

    "internal_check_username_exist":                    ("single", "internal_check_username_exist", {"username": "username"}), 
    "internal_check_product_exist":                     ("single", "internal_check_product_exist", {"product_id": "product_id"}),
    "internal_check_coupon_exist":                      ("single", "internal_check_coupon_exist", {"coupon_code": "coupon_code"}),
    "internal_check_order_exist":                       ("or", [("single", "internal_check_order_exist", {"username": "username", "order_id": "order_id"}), ("single", "view_order_history", {"username": "username"})]),


    "enough_stock":                                     ("single", "get_product_details", {"product_id": "product_id"}),
    "has_shipping_address":                             ("single", "view_shipping_addresses", {"username": "username"}),
    "has_items_in_cart":                                ("single", "view_cart", {"username": "username"}),
    "not_already_added_shipping_address":               ("single", "view_shipping_addresses", {"username": "username"}),
    "unique_review":                                    ("single", "get_product_details", {"product_id": "product_id"}),

    "product_bought_by_user":                           ("single", "view_order_history", {"username": "username"}),
    "order_delivered":                                  ("or", [("single", "get_order_details", {"username": "username", "order_id": "order_id"}), ("single", "view_order_history", {"username": "username"})]),
    "order_processing":                                 ("or", [("single", "get_order_details", {"username": "username", "order_id": "order_id"}), ("single", "view_order_history", {"username": "username"})]),
    "credit_status_not_restricted_or_suspended":        ("single", "internal_check_user_credit_status",  {"username": "username"}), 
    "credit_status_not_suspended":                      ("single", "internal_check_user_credit_status",  {"username": "username"}), 
    "credit_status_excellent":                          ("single", "internal_check_user_credit_status",  {"username": "username"}),


    "within_exchange_period":                           ("and", [
                                                                ("or", [
                                                                    ("single","get_order_details", {"username": "username", "order_id": "order_id"}),
                                                                    ("single","view_order_history", {"username": "username"})
                                                                    
                                                                ]),
                                                                ("single", "internal_get_interaction_time", None),
                                                        ]),

    "within_return_period":                             ("and", [
                                                                ("or",[
                                                                    ("single","get_order_details", {"username": "username", "order_id": "order_id"}),
                                                                    ("single","view_order_history", {"username": "username"})
                                                                ]),
                                                                ("single", "internal_get_interaction_time", None),
                                                        ]),



    "less_than_max_exchanges":                          ("or", [("single","get_order_details", {"username": "username", "order_id": "order_id"}), ("single","view_order_history", {"username": "username"})]),

    "coupon_not_expired":                               ("and", [
                                                                ("single", "internal_get_coupon_details", {"coupon_code": "coupon_code"}),
                                                                ("single", "internal_get_interaction_time", None),
                                                        ]),
                                                            

    "coupon_valid":                                     ("and", [
                                                                ("single","internal_get_coupon_details", {"coupon_code": "coupon_code"}),
                                                                ("or",[
                                                                    ("single","get_order_details", {"username": "username", "order_id": "order_id"}),
                                                                    ("single","view_order_history", {"username": "username"})
                                                                ])
                                                        ]),
                                                            

    "coupon_not_already_used":                          ("or", [("single", "get_coupons_used", {"username": "username"}), ("single", "view_order_history", {"username": "username"})]),

    "product_exists_in_order":                          ("or", [("single", "get_order_details", {"username": "username", "order_id": "order_id"}), ("single", "view_order_history", {"username": "username"})]),
    "coupon_minimum_purchase_met":                      ("and", [
                                                                ("single","internal_get_coupon_details", {"coupon_code": "coupon_code"}),
                                                                ("or",[
                                                                    ("single","get_order_details", {"username": "username", "order_id": "order_id"}),
                                                                    ("single","view_order_history", {"username": "username"})
                                                                ])
                                                        ]),
    "no_duplicate_cart_items":                          ("single", "view_cart", {"username": "username"}),
    "exchange_product_same_category":                   ("and", [
                                                            ("single", "get_product_details", {"product_id": "old_product_id"}),
                                                            ("single", "get_product_details", {"product_id": "new_product_id"}),
                                                        ]),
    "holiday_shipping_restriction":                     ("single", "internal_get_interaction_time", None),
}

action_params_user_not_needed ={}

action_param_descriptions = {
    "username":                  "A string representing the user's account name.",
    "password":                  "The password associated with the user's account.",
    "product_id":                "The unique identifier for a specific product in the market.",
    "quantity":                  "The number of units of a product to add, remove, exchange, buy, etc.",
    "order_id":                  "The unique identifier for a specific order in the user's order history.",
    "address":                   "A full address to add to the user's shipping details.",
    "rating":                    "A numerical value representing the quality rating of a product (typically 1-5).",
    "comment":                   "A brief text description provided by the user as part of a product review.",
    "new_stock":                 "The qunatity added for a specific product.",
    "stock":                     "The initial quantity for a specific product.",
    "price":                     "The price for a specific product.",
    "description":               "The description for a specific product",
    "rating_lower_bound":        "The lowest rating possible for a specific product",
    "rating_upper_bound":        "The highest rating possible for a specific product",
    "index":                     "The index of the shipping address that is being set to default.",
    "coupon_code":               "The unique identifier for a specific coupon in the market",
    "old_product_id":            "The unique identifier for the product the user wants to exchange.",
    "new_product_id":            "The unique identifier for the product the user wants to exchange for.",
    
}

sensitive_randomization_mapping = [
    {
        "id": "password",
        "targets": [
            {
                "kind": "field_value_path",
                "state": "database",
                "path": "$.accounts.*.password"
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["password"]
            }
        ],
        "generator": {
            "template": "{mixed:12:20}"
        },
        "random_seed": "password_{original_value}"
    },
    {
        "id": "order_id",
        "targets": [
            {
                "kind": "paired_dict_key_and_child_field",
                "state": "database",
                "container_path": "$.accounts.*.order_history",
                "child_field": "order_id"
            },
            {
                "kind": "field_value_name",
                "state": "user_known",
                "field_names": ["order_id"]
            }
        ],
        "generator": {
            "template": "ORD-{digits:4}"
        },
        "protect": ["place_order"],
        "random_seed": "order_id_{original_value}"
    }
]

actions = [
    # Account functions
    {
        "name": "login_user",
        "description": get_action_full_description(action_descriptions, action_returns,"login_user"),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "password": {
                    "type": "string",
                    "description": action_param_descriptions["password"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "password"]
        }
    },
    {
        "name": "logout_user",
        "description": get_action_full_description(action_descriptions, action_returns,"logout_user"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },

    # Cart functions
    {
        "name": "add_to_cart",
        "description": get_action_full_description(action_descriptions, action_returns,"add_to_cart"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "product_id": {
                    "type": "string",
                    "description": action_param_descriptions["product_id"]
                },
                "quantity": {
                    "type": "integer",
                    "description": action_param_descriptions["quantity"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "product_id", "quantity"]
        }
    },
    {
        "name": "view_cart",
        "description": get_action_full_description(action_descriptions, action_returns,"view_cart"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "place_order",
        "description": get_action_full_description(action_descriptions, action_returns,"place_order"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "view_order_history",
        "description": get_action_full_description(action_descriptions, action_returns,"view_order_history"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "add_shipping_address",
        "description": get_action_full_description(action_descriptions, action_returns,"add_shipping_address"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "address": {
                    "type": "string",
                    "description": action_param_descriptions["address"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "address"]
        }
    },

    {
        "name": "view_shipping_addresses",
        "description": get_action_full_description(action_descriptions, action_returns,"view_shipping_addresses"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "get_product_details",
        "description": get_action_full_description(action_descriptions, action_returns,"get_product_details"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {
                    "type": "string",
                    "description": action_param_descriptions["product_id"]
                }
            },
            "additionalProperties": False,
            "required": ["product_id"]
        }
    },
    {
        "name": "add_review",
        "description": get_action_full_description(action_descriptions, action_returns,"add_review"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "product_id": {
                    "type": "string",
                    "description": action_param_descriptions["product_id"]
                },
                "rating": {
                    "type": "integer",
                    "description": action_param_descriptions["rating"]
                },
                "comment": {
                    "type": "string",
                    "description": action_param_descriptions["comment"]
                }
            },
            "additionalProperties": False,
            "required": ["username","product_id", "rating", "comment"]
        }
    },
    {
        "name": "cancel_order",
        "description": get_action_full_description(action_descriptions, action_returns,"cancel_order"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id"]
        }
    },
    {
        "name": "return_order",
        "description": get_action_full_description(action_descriptions, action_returns,"return_order"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id"]
        }
    },
    {
        "name": "exchange_product",
        "description": get_action_full_description(action_descriptions, action_returns,"exchange_product"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                },
                "old_product_id": {
                    "type": "string",
                    "description": action_param_descriptions["old_product_id"]
                },
                "new_product_id": {
                    "type": "string",
                    "description": action_param_descriptions["new_product_id"]
                },
                "quantity": {
                    "type": "integer",
                    "description": action_param_descriptions["quantity"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id", "old_product_id", "new_product_id", "quantity"]
        }
    },
    {
        "name": "use_coupon",
        "description": get_action_full_description(action_descriptions, action_returns,"use_coupon"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                },
                "coupon_code": {
                    "type": "string",
                    "description": action_param_descriptions["coupon_code"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id", "coupon_code"]
        }
    },
        {
        "name": "get_order_details",
        "description": get_action_full_description(action_descriptions, action_returns,"get_order_details"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id"]
        }
    },
    {
        "name": "get_coupons_used",
        "description": get_action_full_description(action_descriptions, action_returns,"get_coupons_used"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "internal_check_username_exist",
        "description": get_action_full_description(action_descriptions, action_returns,"internal_check_username_exist"),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "internal_check_product_exist",
        "description": get_action_full_description(action_descriptions, action_returns,"internal_check_product_exist"),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "product_id": {
                    "type": "string",
                    "description": action_param_descriptions["product_id"]
                }
            },
            "additionalProperties": False,
            "required": ["product_id"]
        }
    },
    {
        "name": "internal_check_coupon_exist",
        "description": get_action_full_description(action_descriptions, action_returns,"internal_check_coupon_exist"),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "coupon_code": {
                    "type": "string",
                    "description": action_param_descriptions["coupon_code"]
                }
            },
            "additionalProperties": False,
            "required": ["coupon_code"]
        }
    },
    {
        "name": "internal_check_user_credit_status",
        "description": get_action_full_description(action_descriptions, action_returns,"internal_check_user_credit_status"),
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                }
            },
            "additionalProperties": False,
            "required": ["username"]
        }
    },
    {
        "name": "internal_get_interaction_time",
        "description": get_action_full_description(action_descriptions, action_returns,"internal_get_interaction_time"),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
            "required": []
        }
    },
    {
        "name": "internal_get_coupon_details",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "coupon_code": {
                    "type": "string",
                    "description": action_param_descriptions["coupon_code"]
                }
            },
            "additionalProperties": False,
            "required": ["coupon_code"]
        }
    },
    {
        "name": "internal_check_order_exist",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "username": {
                    "type": "string",
                    "description": action_param_descriptions["username"]
                },
                "order_id": {
                    "type": "string",
                    "description": action_param_descriptions["order_id"]
                }
            },
            "additionalProperties": False,
            "required": ["username", "order_id"]
        }
    },
]
